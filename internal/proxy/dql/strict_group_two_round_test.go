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

package dql

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/mock"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/metadata"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/mocks"
	"github.com/milvus-io/milvus/internal/proxy/shardclient"
	searchreducestream "github.com/milvus-io/milvus/internal/util/searchutil/reduce_stream"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func makeStrictGroupTestSchema() *schemaInfo {
	return mustNewSchemaInfo(&schemapb.CollectionSchema{
		Name: "strict_group_two_round_test",
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
			{FieldID: 101, Name: "grp", DataType: schemapb.DataType_Int64, Nullable: true},
			{FieldID: 102, Name: "vec", DataType: schemapb.DataType_FloatVector},
		},
	})
}

func makeStrictGroupTestTask(t *testing.T, lb shardclient.LBPolicy, mgr shardclient.ShardClientMgr, topK, offset, groupSize int64) (*SearchTask, *planpb.QueryInfo) {
	t.Helper()
	qi := &planpb.QueryInfo{
		Topk:            topK,
		MetricType:      "IP",
		SearchParams:    `{"ef": 64}`,
		GroupByFieldId:  101,
		GroupSize:       groupSize,
		StrictGroupSize: true,
	}
	plan := &planpb.PlanNode{
		Node: &planpb.PlanNode_VectorAnns{
			VectorAnns: &planpb.VectorANNS{
				VectorType: planpb.VectorType_FloatVector,
				FieldId:    102,
				QueryInfo:  qi,
			},
		},
	}
	planBytes, err := proto.Marshal(plan)
	require.NoError(t, err)
	task := &SearchTask{
		ctx:            t.Context(),
		schema:         makeStrictGroupTestSchema(),
		lb:             lb,
		shardClientMgr: mgr,
		SearchRequest: &internalpb.SearchRequest{
			Base:               &commonpb.MsgBase{MsgID: 777},
			CollectionID:       42,
			FieldId:            102,
			Nq:                 1,
			Topk:               topK,
			Offset:             offset,
			MetricType:         "IP",
			GroupByFieldId:     101,
			GroupSize:          groupSize,
			SerializedExprPlan: planBytes,
			SearchType:         internalpb.SearchType_PURE_ANN_SEARCH_NO_FILTER,
		},
		request:           &milvuspb.SearchRequest{},
		queryInfos:        []*planpb.QueryInfo{qi},
		resultBuf:         typeutil.NewConcurrentSet[*internalpb.SearchResults](),
		queryChannelsNode: typeutil.NewConcurrentMap[string, int64](),
	}
	return task, qi
}

func makeStrictGroupShardResult(t *testing.T, channel string, mvcc uint64, topK int64, pks []int64, scores []float32, groups []any) *internalpb.SearchResults {
	t.Helper()
	gb, err := typeutil.NewFieldDataBuilder(schemapb.DataType_Int64, true, len(groups))
	require.NoError(t, err)
	for _, g := range groups {
		gb.Add(g)
	}
	field := gb.Build()
	field.FieldId = 101
	field.FieldName = "grp"
	return &internalpb.SearchResults{
		Status:       merr.Success(),
		MetricType:   "IP",
		NumQueries:   1,
		TopK:         topK,
		ChannelsMvcc: map[string]uint64{channel: mvcc},
		ResultData: &schemapb.SearchResultData{
			NumQueries:         1,
			TopK:               topK,
			Topks:              []int64{int64(len(pks))},
			Ids:                &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: pks}}},
			Scores:             scores,
			PrimaryFieldName:   "pk",
			AllSearchCount:     100,
			GroupByFieldValues: []*schemapb.FieldData{field},
		},
	}
}

func parseStrictGroupBackfillFromReq(t *testing.T, req *querypb.SearchRequest) (int64, []any) {
	t.Helper()
	var plan planpb.PlanNode
	require.NoError(t, proto.Unmarshal(req.GetReq().GetSerializedExprPlan(), &plan))
	var params map[string]json.RawMessage
	require.NoError(t, json.Unmarshal([]byte(plan.GetVectorAnns().GetQueryInfo().GetSearchParams()), &params))
	raw, ok := params[common.StrictGroupBackfillKey]
	require.True(t, ok, "expected strict_group_backfill in Round 2 SearchParams")
	var payload struct {
		PerGroupTopK int64 `json:"per_group_topk"`
		Keys         []any `json:"keys"`
	}
	require.NoError(t, json.Unmarshal(raw, &payload))
	return payload.PerGroupTopK, payload.Keys
}

func TestTwoRoundStrictGroupProxyOrchestration(t *testing.T) {
	paramtable.Init()
	oldTwoRound := paramtable.Get().ProxyCfg.EnableTwoRoundStrictGroup.SwapTempValue("true")
	defer paramtable.Get().ProxyCfg.EnableTwoRoundStrictGroup.SwapTempValue(oldTwoRound)
	oldStream := paramtable.Get().ProxyCfg.EnableReduceStream.SwapTempValue("true")
	defer paramtable.Get().ProxyCfg.EnableReduceStream.SwapTempValue(oldStream)

	supportedHeader := metadata.Pairs(
		searchreducestream.StrictGroupPhase1HeaderKey,
		searchreducestream.StrictGroupPhase1HeaderSupportedValue,
	)

	t.Run("multi_shard_offset_and_cross_shard_recall_recovery", func(t *testing.T) {
		qn1, qn2 := mocks.NewMockQueryNodeClient(t), mocks.NewMockQueryNodeClient(t)
		lb, mgr := shardclient.NewMockLBPolicy(t), shardclient.NewMockShardClientManager(t)
		// limit=2, offset=1 -> topK=3, groupSize=3.
		task, qi := makeStrictGroupTestTask(t, lb, mgr, 3, 1, 3)

		// Round 1:
		// Shard 1 has G10@0.95 (offset group), G20@0.90, G30@0.80, G30@0.75.
		// Shard 2 has G40@0.70 (loses globally); G20 ranked >topK on Shard 2 so absent from Round 1.
		r1Shard1 := makeStrictGroupShardResult(t, "ch1", 1001, 3,
			[]int64{1, 2, 3, 4}, []float32{0.95, 0.90, 0.80, 0.75}, []any{int64(10), int64(20), int64(30), int64(30)})
		r1Shard2 := makeStrictGroupShardResult(t, "ch2", 2002, 3,
			[]int64{5}, []float32{0.70}, []any{int64(40)})

		qn1.EXPECT().SearchStream(mock.Anything).RunAndReturn(func(rpcCtx context.Context, _ ...grpc.CallOption) (querypb.QueryNode_SearchStreamClient, error) {
			md, _ := metadata.FromOutgoingContext(rpcCtx)
			require.Equal(t, []string{"1"}, md.Get(searchreducestream.StrictGroupPhase1OnlyMetadataKey))
			return &testLeaderSearchStream{
				ctx: rpcCtx, header: supportedHeader, chunks: []*internalpb.SearchResults{r1Shard1},
				send: func(open *querypb.SearchStreamRequest) {
					if open.GetRequest() != nil {
						require.True(t, open.GetRequest().GetEnableExprCache())
					}
				},
			}, nil
		}).Once()
		qn2.EXPECT().SearchStream(mock.Anything).RunAndReturn(func(rpcCtx context.Context, _ ...grpc.CallOption) (querypb.QueryNode_SearchStreamClient, error) {
			md, _ := metadata.FromOutgoingContext(rpcCtx)
			require.Equal(t, []string{"1"}, md.Get(searchreducestream.StrictGroupPhase1OnlyMetadataKey))
			return &testLeaderSearchStream{
				ctx: rpcCtx, header: supportedHeader, chunks: []*internalpb.SearchResults{r1Shard2},
				send: func(open *querypb.SearchStreamRequest) {
					if open.GetRequest() != nil {
						require.True(t, open.GetRequest().GetEnableExprCache())
					}
				},
			}, nil
		}).Once()

		// Round 2: Proxy must ask ONLY for U=[20, 30] (skipping offset group 10!),
		// with pinned ChannelsMvcc and EnableExprCache=true.
		// Round 1 stopped immediately upon discovering G30 (PK 3), so PK 4 was not
		// consumed in Round 1. Shard 1's Round 2 returns per_group_topk=3 rows for
		// G30 (PK 3 dup, PK 4, PK 31) plus dup PK 2 for G20.
		// Shard 2 recovers hidden rows PK 21 and PK 22 for G20!
		qn1.EXPECT().Search(mock.Anything, mock.Anything).RunAndReturn(func(_ context.Context, req *querypb.SearchRequest, _ ...grpc.CallOption) (*internalpb.SearchResults, error) {
			require.True(t, req.GetEnableExprCache())
			require.Equal(t, uint64(1001), req.GetReq().GetMvccTimestamp())
			require.EqualValues(t, 2, req.GetReq().GetTopk())
			perGroup, keys := parseStrictGroupBackfillFromReq(t, req)
			require.EqualValues(t, 3, perGroup)
			require.Equal(t, []any{float64(20), float64(30)}, keys, "offset group 10 must be excluded from U")
			return makeStrictGroupShardResult(t, "ch1", 1001, 2,
				[]int64{2, 3, 4, 31}, []float32{0.90, 0.80, 0.75, 0.72}, []any{int64(20), int64(30), int64(30), int64(30)}), nil
		}).Once()
		qn2.EXPECT().Search(mock.Anything, mock.Anything).RunAndReturn(func(_ context.Context, req *querypb.SearchRequest, _ ...grpc.CallOption) (*internalpb.SearchResults, error) {
			require.True(t, req.GetEnableExprCache())
			require.Equal(t, uint64(2002), req.GetReq().GetMvccTimestamp())
			perGroup, keys := parseStrictGroupBackfillFromReq(t, req)
			require.EqualValues(t, 3, perGroup)
			require.Equal(t, []any{float64(20), float64(30)}, keys)
			return makeStrictGroupShardResult(t, "ch2", 2002, 2,
				[]int64{21, 22}, []float32{0.88, 0.85}, []any{int64(20), int64(20)}), nil
		}).Once()

		lb.EXPECT().UpdateCostMetrics(mock.Anything, mock.Anything).Times(4)
		lb.EXPECT().Execute(mock.Anything, mock.Anything).RunAndReturn(func(ctx context.Context, w shardclient.CollectionWorkLoad) error {
			if err := w.Exec(ctx, 1, qn1, "ch1"); err != nil {
				return err
			}
			return w.Exec(ctx, 2, qn2, "ch2")
		}).Twice()

		require.NoError(t, task.Execute(t.Context()))
		collected, err := task.collectSearchResults(t.Context())
		require.NoError(t, err)
		require.Len(t, collected, 1)

		finalRes, err := reduceResults(t.Context(), collected, 1, 3, 1, "IP", schemapb.DataType_Int64, qi, false, false, 42, nil, false)
		require.NoError(t, err)
		// Group 10 skipped by offset=1; G20 has 3 hits (PK 2, 21, 22); G30 has 3 hits (PK 3, 4, 31).
		require.Equal(t, []int64{2, 21, 22, 3, 4, 31}, finalRes.GetResults().GetIds().GetIntId().GetData())
	})

	t.Run("cross_shard_already_filled_skips_round2", func(t *testing.T) {
		qn1, qn2 := mocks.NewMockQueryNodeClient(t), mocks.NewMockQueryNodeClient(t)
		lb, mgr := shardclient.NewMockLBPolicy(t), shardclient.NewMockShardClientManager(t)
		task, _ := makeStrictGroupTestTask(t, lb, mgr, 2, 0, 2)

		// G10 gets 1 hit from ch1 and 1 hit from ch2 (filled across shards to group_size=2!).
		// G20 gets 1 hit from ch1 and 1 hit from ch2 (Wait: Round 1 stops as soon as G20 is discovered,
		// so put both G20 hits above or at cutoff on ch1/ch2 with G10 filled first).
		r1Shard1 := makeStrictGroupShardResult(t, "ch1", 10, 2,
			[]int64{1, 3}, []float32{0.95, 0.90}, []any{int64(10), int64(10)})
		r1Shard2 := makeStrictGroupShardResult(t, "ch2", 20, 2,
			[]int64{2, 4}, []float32{0.92, 0.88}, []any{int64(10), int64(20)})
		// G10 has 2 hits (filled), G20 has 1 hit -> wait: to test U empty, use groupSize=2 with
		// topK=2, offset=1 so G10 (ordinal 0) is skipped and G20 isn't needed if already filled, OR
		// use topK=1, groupSize=2 where ch1 has G10@0.95 and ch2 has G10@0.90... wait: with topK=1
		// stopOnGroupCount stops at 1 hit! To have cross-shard fill in Round 1, topK=2, offset=1,
		// and G10 (ordinal 0) has 1 hit while G20 (ordinal 1) has 2 hits? No: G20 is discovered on hit 2,
		// so at groupCount==2, G10 (discovered BEFORE G20!) can already have 2 hits across ch1+ch2!
		// With topK=2, groupSize=2, offset=0, let's test that G10 (filled cross-shard!) is SKIPPED from U
		// and only G20 is in U!
		_ = r1Shard1
		_ = r1Shard2

		// Case A: topK=2, offset=0, groupSize=2: G10 gets PK 1 (ch1@0.95) + PK 2 (ch2@0.92) BEFORE G20 (ch1@0.80).
		// So G10 is already filled cross-shard (count=2) and MUST NOT be in U; ONLY G20 is in U!
		r1A := makeStrictGroupShardResult(t, "ch1", 10, 2,
			[]int64{1, 3}, []float32{0.95, 0.80}, []any{int64(10), int64(20)})
		r1B := makeStrictGroupShardResult(t, "ch2", 20, 2,
			[]int64{2}, []float32{0.92}, []any{int64(10)})

		qn1.EXPECT().SearchStream(mock.Anything).RunAndReturn(func(rpcCtx context.Context, _ ...grpc.CallOption) (querypb.QueryNode_SearchStreamClient, error) {
			return &testLeaderSearchStream{ctx: rpcCtx, header: supportedHeader, chunks: []*internalpb.SearchResults{r1A}}, nil
		}).Once()
		qn2.EXPECT().SearchStream(mock.Anything).RunAndReturn(func(rpcCtx context.Context, _ ...grpc.CallOption) (querypb.QueryNode_SearchStreamClient, error) {
			return &testLeaderSearchStream{ctx: rpcCtx, header: supportedHeader, chunks: []*internalpb.SearchResults{r1B}}, nil
		}).Once()
		// Round 2 MUST ask ONLY for G20 (G10 already filled across shards!).
		qn1.EXPECT().Search(mock.Anything, mock.Anything).RunAndReturn(func(_ context.Context, req *querypb.SearchRequest, _ ...grpc.CallOption) (*internalpb.SearchResults, error) {
			_, keys := parseStrictGroupBackfillFromReq(t, req)
			require.Equal(t, []any{float64(20)}, keys, "cross-shard filled group 10 must be excluded from U")
			return makeStrictGroupShardResult(t, "ch1", 10, 1, []int64{30}, []float32{0.70}, []any{int64(20)}), nil
		}).Once()
		qn2.EXPECT().Search(mock.Anything, mock.Anything).RunAndReturn(func(_ context.Context, req *querypb.SearchRequest, _ ...grpc.CallOption) (*internalpb.SearchResults, error) {
			_, keys := parseStrictGroupBackfillFromReq(t, req)
			require.Equal(t, []any{float64(20)}, keys)
			return makeStrictGroupShardResult(t, "ch2", 20, 1, nil, nil, nil), nil
		}).Once()
		lb.EXPECT().UpdateCostMetrics(mock.Anything, mock.Anything).Times(4)
		lb.EXPECT().Execute(mock.Anything, mock.Anything).RunAndReturn(func(ctx context.Context, w shardclient.CollectionWorkLoad) error {
			if err := w.Exec(ctx, 1, qn1, "ch1"); err != nil {
				return err
			}
			return w.Exec(ctx, 2, qn2, "ch2")
		}).Twice()

		require.NoError(t, task.Execute(t.Context()))
		collected, err := task.collectSearchResults(t.Context())
		require.NoError(t, err)
		require.Len(t, collected, 1)
		require.Equal(t, []int64{1, 2, 3, 30}, collected[0].GetResultData().GetIds().GetIntId().GetData())
	})

	t.Run("fewer_than_topK_untruncated_skips_round2_vs_truncated_runs_round2", func(t *testing.T) {
		for _, truncated := range []bool{false, true} {
			name := "untruncated"
			if truncated {
				name = "truncated"
			}
			t.Run(name, func(t *testing.T) {
				qn1, qn2 := mocks.NewMockQueryNodeClient(t), mocks.NewMockQueryNodeClient(t)
				lb, mgr := shardclient.NewMockLBPolicy(t), shardclient.NewMockShardClientManager(t)
				// topK=5, groupSize=3, but only 2 distinct groups returned in Round 1.
				task, _ := makeStrictGroupTestTask(t, lb, mgr, 5, 0, 3)

				r1A := makeStrictGroupShardResult(t, "ch1", 10, 5, []int64{1}, []float32{0.9}, []any{int64(10)})
				r1B := makeStrictGroupShardResult(t, "ch2", 20, 5, []int64{2}, []float32{0.8}, []any{int64(20)})
				var tr2 metadata.MD
				if truncated {
					tr2 = metadata.Pairs(searchreducestream.StrictGroupPhase1TruncatedTrailerKey, "1")
				}

				qn1.EXPECT().SearchStream(mock.Anything).RunAndReturn(func(rpcCtx context.Context, _ ...grpc.CallOption) (querypb.QueryNode_SearchStreamClient, error) {
					return &testLeaderSearchStream{ctx: rpcCtx, header: supportedHeader, chunks: []*internalpb.SearchResults{r1A}}, nil
				}).Once()
				qn2.EXPECT().SearchStream(mock.Anything).RunAndReturn(func(rpcCtx context.Context, _ ...grpc.CallOption) (querypb.QueryNode_SearchStreamClient, error) {
					return &testLeaderSearchStream{ctx: rpcCtx, header: supportedHeader, trailer: tr2, chunks: []*internalpb.SearchResults{r1B}}, nil
				}).Once()

				if truncated {
					qn1.EXPECT().Search(mock.Anything, mock.Anything).Return(
						makeStrictGroupShardResult(t, "ch1", 10, 2, []int64{11, 12}, []float32{0.7, 0.6}, []any{int64(10), int64(10)}), nil,
					).Once()
					qn2.EXPECT().Search(mock.Anything, mock.Anything).Return(
						makeStrictGroupShardResult(t, "ch2", 20, 2, []int64{21}, []float32{0.5}, []any{int64(20)}), nil,
					).Once()
					lb.EXPECT().UpdateCostMetrics(mock.Anything, mock.Anything).Times(4)
					lb.EXPECT().Execute(mock.Anything, mock.Anything).RunAndReturn(func(ctx context.Context, w shardclient.CollectionWorkLoad) error {
						if err := w.Exec(ctx, 1, qn1, "ch1"); err != nil {
							return err
						}
						return w.Exec(ctx, 2, qn2, "ch2")
					}).Twice()
				} else {
					// NO unary Search calls allowed when untruncated!
					lb.EXPECT().UpdateCostMetrics(mock.Anything, mock.Anything).Times(2)
					lb.EXPECT().Execute(mock.Anything, mock.Anything).RunAndReturn(func(ctx context.Context, w shardclient.CollectionWorkLoad) error {
						if err := w.Exec(ctx, 1, qn1, "ch1"); err != nil {
							return err
						}
						return w.Exec(ctx, 2, qn2, "ch2")
					}).Once()
				}

				require.NoError(t, task.Execute(t.Context()))
				collected, err := task.collectSearchResults(t.Context())
				require.NoError(t, err)
				require.Len(t, collected, 1)
				if truncated {
					require.Equal(t, []int64{1, 2, 11, 12, 21}, collected[0].GetResultData().GetIds().GetIntId().GetData())
				} else {
					require.Equal(t, []int64{1, 2}, collected[0].GetResultData().GetIds().GetIntId().GetData())
				}
			})
		}
	})

	t.Run("rolling_upgrade_mixed_old_shard_skips_round2", func(t *testing.T) {
		qnNew, qnOld := mocks.NewMockQueryNodeClient(t), mocks.NewMockQueryNodeClient(t)
		lb, mgr := shardclient.NewMockLBPolicy(t), shardclient.NewMockShardClientManager(t)
		task, _ := makeStrictGroupTestTask(t, lb, mgr, 2, 0, 2)

		r1New := makeStrictGroupShardResult(t, "ch1", 10, 2,
			[]int64{1, 3}, []float32{0.95, 0.70}, []any{int64(10), int64(10)})
		r1Old := makeStrictGroupShardResult(t, "ch2", 20, 2,
			[]int64{2, 4}, []float32{0.85, 0.65}, []any{int64(20), int64(20)})

		qnNew.EXPECT().SearchStream(mock.Anything).RunAndReturn(func(rpcCtx context.Context, _ ...grpc.CallOption) (querypb.QueryNode_SearchStreamClient, error) {
			return &testLeaderSearchStream{ctx: rpcCtx, header: supportedHeader, chunks: []*internalpb.SearchResults{r1New}}, nil
		}).Once()
		// Old shard omits strict-group-phase1: supported header.
		qnOld.EXPECT().SearchStream(mock.Anything).RunAndReturn(func(rpcCtx context.Context, _ ...grpc.CallOption) (querypb.QueryNode_SearchStreamClient, error) {
			return &testLeaderSearchStream{ctx: rpcCtx, chunks: []*internalpb.SearchResults{r1Old}}, nil
		}).Once()
		lb.EXPECT().UpdateCostMetrics(mock.Anything, mock.Anything).Times(2)
		lb.EXPECT().Execute(mock.Anything, mock.Anything).RunAndReturn(func(ctx context.Context, w shardclient.CollectionWorkLoad) error {
			if err := w.Exec(ctx, 1, qnNew, "ch1"); err != nil {
				return err
			}
			return w.Exec(ctx, 2, qnOld, "ch2")
		}).Once()

		require.NoError(t, task.Execute(t.Context()))
		collected, err := task.collectSearchResults(t.Context())
		require.NoError(t, err)
		require.Len(t, collected, 1)
		// Consumed via normal ReduceStream (not stopOnGroupCount), preserving all 4 hits without Round 2.
		require.Equal(t, []int64{1, 2, 3, 4}, collected[0].GetResultData().GetIds().GetIntId().GetData())
	})

	t.Run("round2_unsupported_falls_back_to_batch", func(t *testing.T) {
		qn1 := mocks.NewMockQueryNodeClient(t)
		lb, mgr := shardclient.NewMockLBPolicy(t), shardclient.NewMockShardClientManager(t)
		task, _ := makeStrictGroupTestTask(t, lb, mgr, 2, 0, 2)

		r1 := makeStrictGroupShardResult(t, "ch1", 10, 2,
			[]int64{1, 2}, []float32{0.95, 0.85}, []any{int64(10), int64(20)})
		batchFallback := makeStrictGroupShardResult(t, "ch1", 11, 2,
			[]int64{1, 11, 2, 22}, []float32{0.95, 0.90, 0.85, 0.80}, []any{int64(10), int64(10), int64(20), int64(20)})

		qn1.EXPECT().SearchStream(mock.Anything).RunAndReturn(func(rpcCtx context.Context, _ ...grpc.CallOption) (querypb.QueryNode_SearchStreamClient, error) {
			return &testLeaderSearchStream{ctx: rpcCtx, header: supportedHeader, chunks: []*internalpb.SearchResults{r1}}, nil
		}).Once()
		// 1st unary Search = Round 2 backfill -> returns ErrSegcoreUnsupported.
		// 2nd unary Search = Batch fallback (no strict_group_backfill) -> returns full Batch result.
		searchCalls := 0
		qn1.EXPECT().Search(mock.Anything, mock.Anything).RunAndReturn(func(_ context.Context, req *querypb.SearchRequest, _ ...grpc.CallOption) (*internalpb.SearchResults, error) {
			searchCalls++
			if searchCalls == 1 {
				_, keys := parseStrictGroupBackfillFromReq(t, req)
				require.Equal(t, []any{float64(10), float64(20)}, keys)
				return &internalpb.SearchResults{Status: merr.Status(merr.ErrSegcoreUnsupported)}, nil
			}
			var plan planpb.PlanNode
			require.NoError(t, proto.Unmarshal(req.GetReq().GetSerializedExprPlan(), &plan))
			require.NotContains(t, plan.GetVectorAnns().GetQueryInfo().GetSearchParams(), common.StrictGroupBackfillKey)
			return batchFallback, nil
		}).Twice()

		lb.EXPECT().UpdateCostMetrics(mock.Anything, mock.Anything).Times(2)
		lb.EXPECT().Execute(mock.Anything, mock.Anything).RunAndReturn(func(ctx context.Context, w shardclient.CollectionWorkLoad) error {
			return w.Exec(ctx, 1, qn1, "ch1")
		}).Times(3)

		require.NoError(t, task.Execute(t.Context()))
		collected, err := task.collectSearchResults(t.Context())
		require.NoError(t, err)
		require.Len(t, collected, 1)
		require.Equal(t, []int64{1, 11, 2, 22}, collected[0].GetResultData().GetIds().GetIntId().GetData())
	})
}
