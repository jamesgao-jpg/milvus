// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package querynodev2

import (
	"context"
	"io"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/util/reduce"
	searchreducestream "github.com/milvus-io/milvus/internal/util/searchutil/reduce_stream"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

func makeGroupByTestPlanBytes(t *testing.T, qi *planpb.QueryInfo, scorers []*planpb.ScoreFunction, chains []*schemapb.FunctionChain) []byte {
	t.Helper()
	plan := &planpb.PlanNode{
		Node: &planpb.PlanNode_VectorAnns{
			VectorAnns: &planpb.VectorANNS{
				FieldId:   100,
				QueryInfo: qi,
			},
		},
		Scorers:                 scorers,
		QuerynodeFunctionChains: chains,
	}
	b, err := proto.Marshal(plan)
	require.NoError(t, err)
	return b
}

func TestIsEligibleGroupBySegmentIteratorRequest(t *testing.T) {
	validPlan := makeGroupByTestPlanBytes(t, &planpb.QueryInfo{
		Topk:           10,
		GroupByFieldId: 101,
		GroupSize:      2,
	}, nil, nil)
	baseReq := func() *querypb.SearchRequest {
		return &querypb.SearchRequest{
			Scope: querypb.DataScope_Historical,
			Req: &internalpb.SearchRequest{
				Nq:                 1,
				Topk:               10,
				GroupByFieldId:     101,
				GroupSize:          2,
				PlaceholderGroup:   []byte("ph"),
				SerializedExprPlan: validPlan,
			},
		}
	}

	assert.True(t, isEligibleGroupBySegmentIteratorRequest(baseReq()))

	// Multi-field group_by is eligible.
	multi := baseReq()
	multi.Req.GroupByFieldId = -1
	multi.Req.GroupByFieldIds = []int64{101, 102}
	multi.Req.SerializedExprPlan = makeGroupByTestPlanBytes(t, &planpb.QueryInfo{
		Topk:            10,
		GroupByFieldId:  -1,
		GroupByFieldIds: []int64{101, 102},
		GroupSize:       1,
	}, nil, nil)
	assert.True(t, isEligibleGroupBySegmentIteratorRequest(multi))

	// Streaming (growing) scope -> ineligible.
	growing := baseReq()
	growing.Scope = querypb.DataScope_Streaming
	assert.False(t, isEligibleGroupBySegmentIteratorRequest(growing))

	// FilterOnly -> ineligible.
	filterOnly := baseReq()
	filterOnly.FilterOnly = true
	assert.False(t, isEligibleGroupBySegmentIteratorRequest(filterOnly))

	// strict_group_size = true with group_size > 1 -> ineligible in Phase 1.
	strictReq := baseReq()
	strictReq.Req.SerializedExprPlan = makeGroupByTestPlanBytes(t, &planpb.QueryInfo{
		Topk:            10,
		GroupByFieldId:  101,
		GroupSize:       2,
		StrictGroupSize: true,
	}, nil, nil)
	assert.False(t, isEligibleGroupBySegmentIteratorRequest(strictReq))

	// strict_group_size = true with group_size == 1 -> eligible in single-round Phase 1.
	strictSingleReq := baseReq()
	strictSingleReq.Req.SerializedExprPlan = makeGroupByTestPlanBytes(t, &planpb.QueryInfo{
		Topk:            10,
		GroupByFieldId:  101,
		GroupSize:       1,
		StrictGroupSize: true,
	}, nil, nil)
	assert.True(t, isEligibleGroupBySegmentIteratorRequest(strictSingleReq))

	// Non-group-by plain ANN -> ineligible.
	plain := baseReq()
	plain.Req.GroupByFieldId = -1
	plain.Req.SerializedExprPlan = makeGroupByTestPlanBytes(t, &planpb.QueryInfo{
		Topk:           10,
		GroupByFieldId: -1,
	}, nil, nil)
	assert.False(t, isEligibleGroupBySegmentIteratorRequest(plain))

	// Hybrid / scorers / QN function chains -> ineligible.
	hybrid := baseReq()
	hybrid.Req.IsAdvanced = true
	assert.False(t, isEligibleGroupBySegmentIteratorRequest(hybrid))

	withScorer := baseReq()
	withScorer.Req.SerializedExprPlan = makeGroupByTestPlanBytes(t, &planpb.QueryInfo{
		Topk:           10,
		GroupByFieldId: 101,
	}, []*planpb.ScoreFunction{{}}, nil)
	assert.False(t, isEligibleGroupBySegmentIteratorRequest(withScorer))

	withChain := baseReq()
	withChain.Req.SerializedExprPlan = makeGroupByTestPlanBytes(t, &planpb.QueryInfo{
		Topk:           10,
		GroupByFieldId: 101,
	}, nil, []*schemapb.FunctionChain{{}})
	assert.False(t, isEligibleGroupBySegmentIteratorRequest(withChain))
}

func TestResolveGroupBySegmentIteratorBatchSize(t *testing.T) {
	assert.Equal(t, int64(0), resolveGroupBySegmentIteratorBatchSize(10, 1, 0))
	assert.Equal(t, int64(0), resolveGroupBySegmentIteratorBatchSize(10, 1, -1))
	assert.Equal(t, int64(4), resolveGroupBySegmentIteratorBatchSize(10, 1, 4))
	assert.Equal(t, int64(10), resolveGroupBySegmentIteratorBatchSize(10, 1, 32))
	assert.Equal(t, int64(25), resolveGroupBySegmentIteratorBatchSize(10, 3, 25))
	assert.Equal(t, int64(30), resolveGroupBySegmentIteratorBatchSize(10, 3, 50))
}

type mockGroupHit struct {
	pk    int64
	score float32
	group int64
}

func makeGroupSearchChunk(nq, topK int64, q int, hits []mockGroupHit, scannedRemote, scannedTotal int64) *internalpb.SearchResults {
	topks := make([]int64, nq)
	topks[q] = int64(len(hits))
	pks := make([]int64, len(hits))
	scores := make([]float32, len(hits))
	groups := make([]int64, len(hits))
	valid := make([]bool, len(hits))
	for i, h := range hits {
		pks[i] = h.pk
		scores[i] = h.score
		groups[i] = h.group
		valid[i] = true
	}
	return &internalpb.SearchResults{
		Status:             merr.Success(),
		NumQueries:         nq,
		TopK:               topK,
		MetricType:         "IP",
		ScannedRemoteBytes: scannedRemote,
		ScannedTotalBytes:  scannedTotal,
		ResultData: &schemapb.SearchResultData{
			NumQueries: nq,
			TopK:       topK,
			Topks:      topks,
			Ids:        &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: pks}}},
			Scores:     scores,
			GroupByFieldValues: []*schemapb.FieldData{{
				FieldId:   101,
				FieldName: "grp",
				Type:      schemapb.DataType_Int64,
				ValidData: valid,
				Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{
					ValidData: valid,
					Data:      &schemapb.ScalarField_LongData{LongData: &schemapb.LongArray{Data: groups}},
				}},
			}},
		},
	}
}

func TestGroupBySegmentIteratorEarlyStopAndSkipToQuery(t *testing.T) {
	// 2 segments, nq=2, topK=3, group_size=1.
	// For q=0: seg0 has top-scoring distinct groups across 2 pulls; seg1 has lower scores
	// so seg1 must only be pulled once for q=0, then SkipToQuery(1) skips seg1's remaining q=0 batch!
	const nq = 2
	const topK = 3

	seg0Batches := [][][]mockGroupHit{
		{
			{{pk: 1, score: 0.99, group: 10}, {pk: 2, score: 0.95, group: 20}},
			{{pk: 3, score: 0.90, group: 30}},
		},
		{
			{{pk: 11, score: 0.50, group: 100}},
		},
	}
	seg1Batches := [][][]mockGroupHit{
		{
			{{pk: 4, score: 0.40, group: 40}},
			{{pk: 5, score: 0.30, group: 50}}, // Must never be pulled for q=0!
		},
		{
			{{pk: 12, score: 0.98, group: 200}, {pk: 13, score: 0.96, group: 300}},
			{{pk: 14, score: 0.92, group: 400}},
		},
	}

	makeChild := func(batches [][][]mockGroupHit) (*groupBySegmentIteratorStream, *[]int) {
		var mu sync.Mutex
		pullsPerQ := make([]int, nq)
		curQ := 0
		curBatch := 0
		minQ := &atomic.Int64{}
		stream := &groupBySegmentIteratorStream{
			minQueryIdx: minQ,
		}
		stream.SegmentIterator = reduce.NewSegmentIterator(
			context.Background(),
			func(ctx context.Context) (*internalpb.SearchResults, error) {
				mu.Lock()
				defer mu.Unlock()
				if target := int(minQ.Load()); target > curQ {
					curQ = target
					curBatch = 0
				}
				for curQ < len(batches) && curBatch >= len(batches[curQ]) {
					curQ++
					curBatch = 0
				}
				if curQ >= len(batches) {
					return nil, io.EOF
				}
				hits := batches[curQ][curBatch]
				q := curQ
				curBatch++
				pullsPerQ[q]++
				return makeGroupSearchChunk(nq, topK, q, hits, 10, 100), nil
			},
			nil,
			nil,
		)
		return stream, &pullsPerQ
	}

	c0, pulls0 := makeChild(seg0Batches)
	c1, pulls1 := makeChild(seg1Batches)

	reducer := searchreducestream.NewShardReduceStream(
		&internalpb.SearchRequest{
			Nq:             nq,
			Topk:           topK,
			GroupByFieldId: 101,
			GroupSize:      1,
		},
		[]searchreducestream.ReduceStream{c0, c1},
		schemapb.DataType_Int64,
		1<<20,
		1<<20,
	)
	defer reducer.Close()

	var merged *schemapb.SearchResultData
	var totalRemote, totalScanned int64
	for {
		chunk, err := reducer.Recv()
		if err == io.EOF {
			break
		}
		require.NoError(t, err)
		totalRemote += chunk.GetScannedRemoteBytes()
		totalScanned += chunk.GetScannedTotalBytes()
		if merged == nil {
			merged = chunk.GetResultData()
		} else {
			merged = searchreducestream.AppendSearchData(merged, chunk.GetResultData())
		}
	}

	require.NotNil(t, merged)
	assert.Equal(t, []int64{3, 3}, merged.GetTopks())
	assert.Equal(t, []int64{1, 2, 3, 12, 13, 14}, merged.GetIds().GetIntId().GetData())
	assert.Equal(t, []int64{10, 20, 30, 200, 300, 400}, merged.GetGroupByFieldValues()[0].GetScalars().GetLongData().GetData())

	// Losing segment seg1 must stop after 1 pull on q=0 (SkipToQuery(1) skipped batch 2).
	assert.Equal(t, []int{2, 1}, *pulls0)
	assert.Equal(t, []int{1, 2}, *pulls1)
	// All 6 pulls across c0 (3) and c1 (3) must accumulate storage scan bytes.
	assert.Equal(t, int64(60), totalRemote)
	assert.Equal(t, int64(600), totalScanned)
}
