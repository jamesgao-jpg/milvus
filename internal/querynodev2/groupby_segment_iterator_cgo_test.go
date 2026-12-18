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
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"net"
	"path/filepath"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/test/bufconn"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/mocks/util/mock_segcore"
	"github.com/milvus-io/milvus/internal/querynodev2/segments"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/internal/util/indexcgowrapper"
	"github.com/milvus-io/milvus/internal/util/initcore"
	"github.com/milvus-io/milvus/internal/util/reduce"
	searchreducestream "github.com/milvus-io/milvus/internal/util/searchutil/reduce_stream"
	"github.com/milvus-io/milvus/internal/util/searchutil/scheduler"
	"github.com/milvus-io/milvus/internal/util/segcore"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/proto/segcorepb"
	"github.com/milvus-io/milvus/pkg/v3/util/funcutil"
	"github.com/milvus-io/milvus/pkg/v3/util/lifetime"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/metric"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/resource"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

const (
	gbTestDim      = 8
	gbFieldPK      = int64(100)
	gbFieldGrpI64  = int64(101)
	gbFieldGrpStr  = int64(102)
	gbFieldPayload = int64(103)
	gbFieldVec     = int64(104)
	gbTestCollID   = int64(9001)
	gbTestPartID   = int64(901)
	gbTestChannel  = "by-dev-rootcoord-dml_0_9001v0"
	gbTestMVCC     = uint64(500)
)

type gbTestRow struct {
	pk      int64
	grpI64  *int64
	grpStr  *string
	payload string
	vec     []float32
}

func gbInt64Ptr(v int64) *int64    { return &v }
func gbStringPtr(v string) *string { return &v }

func makeGBVec(x0 float32) []float32 {
	v := make([]float32, gbTestDim)
	v[0] = x0
	return v
}

func buildGBTestSchema() *schemapb.CollectionSchema {
	return &schemapb.CollectionSchema{
		Name: "groupby_segiter_cgo_test",
		Fields: []*schemapb.FieldSchema{
			{
				FieldID:  common.RowIDField,
				Name:     common.RowIDFieldName,
				DataType: schemapb.DataType_Int64,
			},
			{
				FieldID:  common.TimeStampField,
				Name:     common.TimeStampFieldName,
				DataType: schemapb.DataType_Int64,
			},
			{
				FieldID:      gbFieldPK,
				Name:         "pk",
				IsPrimaryKey: true,
				DataType:     schemapb.DataType_Int64,
			},
			{
				FieldID:  gbFieldGrpI64,
				Name:     "grp_i64",
				DataType: schemapb.DataType_Int64,
				Nullable: true,
			},
			{
				FieldID:  gbFieldGrpStr,
				Name:     "grp_str",
				DataType: schemapb.DataType_VarChar,
				Nullable: true,
				TypeParams: []*commonpb.KeyValuePair{
					{Key: common.MaxLengthKey, Value: "64"},
				},
			},
			{
				FieldID:  gbFieldPayload,
				Name:     "payload",
				DataType: schemapb.DataType_VarChar,
				TypeParams: []*commonpb.KeyValuePair{
					{Key: common.MaxLengthKey, Value: "64"},
				},
			},
			{
				FieldID:  gbFieldVec,
				Name:     "vec",
				DataType: schemapb.DataType_FloatVector,
				TypeParams: []*commonpb.KeyValuePair{
					{Key: common.DimKey, Value: strconv.Itoa(gbTestDim)},
				},
			},
		},
	}
}

func buildGBIndexMeta() *segcorepb.CollectionIndexMeta {
	return &segcorepb.CollectionIndexMeta{
		MaxIndexRowCount: 100000,
		IndexMetas: []*segcorepb.FieldIndexMeta{
			{
				CollectionID: gbTestCollID,
				FieldID:      gbFieldVec,
				IndexName:    "hnsw_vec_idx",
				TypeParams: []*commonpb.KeyValuePair{
					{Key: common.DimKey, Value: strconv.Itoa(gbTestDim)},
				},
				IndexParams: []*commonpb.KeyValuePair{
					{Key: common.IndexTypeKey, Value: "HNSW"},
					{Key: common.MetricTypeKey, Value: metric.L2},
					{Key: "M", Value: "16"},
					{Key: "efConstruction", Value: "64"},
				},
			},
		},
	}
}

func buildGBInsertData(rows []gbTestRow) (*storage.InsertData, []float32) {
	n := len(rows)
	rowIDs := make([]int64, n)
	tss := make([]int64, n)
	pks := make([]int64, n)
	grpI64Data := make([]int64, n)
	grpI64Valid := make([]bool, n)
	grpStrData := make([]string, n)
	grpStrValid := make([]bool, n)
	payloads := make([]string, n)
	vecs := make([]float32, 0, n*gbTestDim)

	for i, r := range rows {
		rowIDs[i] = r.pk
		tss[i] = 100
		pks[i] = r.pk
		if r.grpI64 != nil {
			grpI64Data[i] = *r.grpI64
			grpI64Valid[i] = true
		}
		if r.grpStr != nil {
			grpStrData[i] = *r.grpStr
			grpStrValid[i] = true
		}
		payloads[i] = r.payload
		vecs = append(vecs, r.vec...)
	}

	return &storage.InsertData{
		Data: map[int64]storage.FieldData{
			common.RowIDField:     &storage.Int64FieldData{Data: rowIDs},
			common.TimeStampField: &storage.Int64FieldData{Data: tss},
			gbFieldPK:             &storage.Int64FieldData{Data: pks},
			gbFieldGrpI64:         &storage.Int64FieldData{Data: grpI64Data, ValidData: grpI64Valid},
			gbFieldGrpStr:         &storage.StringFieldData{Data: grpStrData, ValidData: grpStrValid},
			gbFieldPayload:        &storage.StringFieldData{Data: payloads},
			gbFieldVec:            &storage.FloatVectorFieldData{Data: vecs, Dim: gbTestDim},
		},
	}, vecs
}

func saveGBHNSWIndex(t *testing.T, cm storage.ChunkManager, segID int64, vecs []float32) *querypb.FieldIndexInfo {
	t.Helper()
	typeParams := map[string]string{
		common.DimKey: strconv.Itoa(gbTestDim),
	}
	indexParams := map[string]string{
		common.IndexTypeKey:    "HNSW",
		common.MetricTypeKey:   metric.L2,
		"M":                    "16",
		"efConstruction":       "64",
		"index_mode":           "cpu",
		common.LoadPriorityKey: "HIGH",
	}
	idx, err := indexcgowrapper.NewCgoIndex(schemapb.DataType_FloatVector, typeParams, indexParams)
	require.NoError(t, err)
	defer idx.Delete()

	require.NoError(t, idx.Build(indexcgowrapper.GenFloatVecDataset(vecs)))
	binarySet, err := idx.Serialize()
	require.NoError(t, err)

	codec := storage.NewIndexFileBinlogCodec()
	blobs, err := codec.Serialize(
		segID, 0, gbTestCollID, gbTestPartID, segID, gbFieldVec,
		indexParams, "hnsw_vec_idx", 1, binarySet,
	)
	require.NoError(t, err)

	paths := make([]string, 0, len(blobs))
	for _, b := range blobs {
		p := filepath.Join(cm.RootPath(), "index_files", strconv.FormatInt(segID, 10), b.Key)
		require.NoError(t, cm.Write(context.Background(), p, b.Value))
		paths = append(paths, p)
	}
	eng := segcore.GetIndexEngineInfo()
	mergedParams := funcutil.Map2KeyValuePair(indexParams)
	mergedParams = append(mergedParams, &commonpb.KeyValuePair{Key: common.DimKey, Value: strconv.Itoa(gbTestDim)})
	return &querypb.FieldIndexInfo{
		FieldID:             gbFieldVec,
		IndexName:           "hnsw_vec_idx",
		IndexID:             1,
		BuildID:             segID,
		IndexParams:         mergedParams,
		IndexFilePaths:      paths,
		CurrentIndexVersion: eng.CurrentIndexVersion,
	}
}

func makeGBPlaceholderGroupBytes(t *testing.T, queries [][]float32) []byte {
	t.Helper()
	values := make([][]byte, len(queries))
	for i, q := range queries {
		buf := make([]byte, len(q)*4)
		for j, f := range q {
			binary.LittleEndian.PutUint32(buf[j*4:], math.Float32bits(f))
		}
		values[i] = buf
	}
	phg := &commonpb.PlaceholderGroup{
		Placeholders: []*commonpb.PlaceholderValue{
			{
				Tag:    "$0",
				Type:   commonpb.PlaceholderType_FloatVector,
				Values: values,
			},
		},
	}
	b, err := proto.Marshal(phg)
	require.NoError(t, err)
	return b
}

type gbRequestOpts struct {
	segIDs          []int64
	queries         [][]float32
	topK            int64
	groupByFieldIDs []int64
	groupSize       int64
	strictGroupSize bool
	searchParams    string
	outputFieldIDs  []int64
	predicates      *planpb.Expr
}

func makeGBSearchRequest(t *testing.T, opts gbRequestOpts) *querypb.SearchRequest {
	t.Helper()
	searchParams := opts.searchParams
	if searchParams == "" {
		searchParams = `{"ef": 64}`
	}
	qi := &planpb.QueryInfo{
		Topk:            opts.topK,
		MetricType:      metric.L2,
		SearchParams:    searchParams,
		GroupSize:       opts.groupSize,
		StrictGroupSize: opts.strictGroupSize,
	}
	var legacyGB int64 = -1
	var multiGB []int64
	if len(opts.groupByFieldIDs) == 1 {
		qi.GroupByFieldId = opts.groupByFieldIDs[0]
		legacyGB = opts.groupByFieldIDs[0]
	} else {
		qi.GroupByFieldId = -1
		qi.GroupByFieldIds = opts.groupByFieldIDs
		multiGB = opts.groupByFieldIDs
	}

	plan := &planpb.PlanNode{
		Node: &planpb.PlanNode_VectorAnns{
			VectorAnns: &planpb.VectorANNS{
				VectorType:     planpb.VectorType_FloatVector,
				Predicates:     opts.predicates,
				QueryInfo:      qi,
				PlaceholderTag: "$0",
				FieldId:        gbFieldVec,
			},
		},
		OutputFieldIds: opts.outputFieldIDs,
	}
	planBytes, err := proto.Marshal(plan)
	require.NoError(t, err)

	return &querypb.SearchRequest{
		Req: &internalpb.SearchRequest{
			Base:               &commonpb.MsgBase{MsgID: 12345},
			CollectionID:       gbTestCollID,
			PartitionIDs:       []int64{gbTestPartID},
			SerializedExprPlan: planBytes,
			PlaceholderGroup:   makeGBPlaceholderGroupBytes(t, opts.queries),
			DslType:            commonpb.DslType_BoolExprV1,
			Nq:                 int64(len(opts.queries)),
			Topk:               opts.topK,
			MetricType:         metric.L2,
			MvccTimestamp:      gbTestMVCC,
			GroupByFieldId:     legacyGB,
			GroupByFieldIds:    multiGB,
			GroupSize:          opts.groupSize,
		},
		DmlChannels:     []string{gbTestChannel},
		SegmentIDs:      opts.segIDs,
		Scope:           querypb.DataScope_Historical,
		TotalChannelNum: 1,
	}
}

func decodeSearchResultsData(t *testing.T, resp *internalpb.SearchResults) *schemapb.SearchResultData {
	t.Helper()
	require.True(t, merr.Ok(resp.GetStatus()), "status=%v", resp.GetStatus())
	if resp.GetResultData() != nil {
		return resp.GetResultData()
	}
	if len(resp.GetSlicedBlob()) == 0 {
		return nil
	}
	defer resource.MsgPins.Release(resp)
	var data schemapb.SearchResultData
	require.NoError(t, resource.UnmarshalSearchResultData(resp.GetSlicedBlob(), &data))
	return &data
}

func drainSearchStream(t *testing.T, stream searchreducestream.ReduceStream) (*schemapb.SearchResultData, *internalpb.SearchResults, int) {
	t.Helper()
	var merged *schemapb.SearchResultData
	var first *internalpb.SearchResults
	chunks := 0
	for {
		chunk, err := stream.Recv()
		if err == io.EOF {
			break
		}
		require.NoError(t, err)
		require.True(t, merr.Ok(chunk.GetStatus()), "chunk status=%v", chunk.GetStatus())
		chunks++
		if first == nil {
			first = chunk
		}
		data := decodeSearchResultsData(t, chunk)
		if data == nil {
			continue
		}
		if merged == nil {
			merged = data
		} else {
			merged = searchreducestream.AppendSearchData(merged, data)
		}
	}
	return merged, first, chunks
}

func assertGroupBySearchDataEqual(t *testing.T, want, got *schemapb.SearchResultData, groupFieldIDs []int64) {
	t.Helper()
	require.NotNil(t, want)
	require.NotNil(t, got)
	assert.Equal(t, want.GetNumQueries(), got.GetNumQueries())
	assert.Equal(t, want.GetTopK(), got.GetTopK())
	assert.Equal(t, want.GetTopks(), got.GetTopks())
	assert.Equal(t, want.GetAllSearchCount(), got.GetAllSearchCount())
	assert.Equal(t, want.GetIds().GetIntId().GetData(), got.GetIds().GetIntId().GetData())
	require.Len(t, got.GetScores(), len(want.GetScores()))
	for i := range want.GetScores() {
		assert.InDelta(t, want.GetScores()[i], got.GetScores()[i], 1e-4, "score mismatch at row %d", i)
	}

	// Compare group-by values per requested column using GetDataIterator so
	// compact vs dense nullable encodings compare by logical row values.
	hitCount := len(want.GetScores())
	for _, fid := range groupFieldIDs {
		wantField := reduce.FindGroupByFieldData(want, fid, len(groupFieldIDs) == 1)
		gotField := reduce.FindGroupByFieldData(got, fid, len(groupFieldIDs) == 1)
		if hitCount == 0 {
			continue
		}
		require.NotNil(t, wantField, "missing batch group field %d", fid)
		require.NotNil(t, gotField, "missing stream group field %d", fid)
		wantIter := typeutil.GetDataIterator(wantField)
		gotIter := typeutil.GetDataIterator(gotField)
		for row := 0; row < hitCount; row++ {
			assert.Equal(t, reduce.NormalizeScalar(wantIter(row)), reduce.NormalizeScalar(gotIter(row)),
				"group field %d mismatch at row %d", fid, row)
		}
	}

	// Compare output fields.
	require.Len(t, got.GetFieldsData(), len(want.GetFieldsData()))
	for i := range want.GetFieldsData() {
		wf, gf := want.GetFieldsData()[i], got.GetFieldsData()[i]
		assert.Equal(t, wf.GetFieldId(), gf.GetFieldId())
		assert.Equal(t, wf.GetType(), gf.GetType())
		if hitCount == 0 {
			continue
		}
		wantIter := typeutil.GetDataIterator(wf)
		gotIter := typeutil.GetDataIterator(gf)
		for row := 0; row < hitCount; row++ {
			assert.Equal(t, wantIter(row), gotIter(row), "output field %d mismatch at row %d", wf.GetFieldId(), row)
		}
	}
}

func makeGrpI64RangePredicate(op planpb.OpType, val int64) *planpb.Expr {
	return &planpb.Expr{
		Expr: &planpb.Expr_UnaryRangeExpr{
			UnaryRangeExpr: &planpb.UnaryRangeExpr{
				ColumnInfo: &planpb.ColumnInfo{
					FieldId:  gbFieldGrpI64,
					DataType: schemapb.DataType_Int64,
					Nullable: true,
				},
				Op: op,
				Value: &planpb.GenericValue{
					Val: &planpb.GenericValue_Int64Val{Int64Val: val},
				},
			},
		},
	}
}

func TestGroupBySegmentIteratorEndToEndCGO(t *testing.T) {
	paramtable.Init()
	ctx := context.Background()
	rootPath := fmt.Sprintf("groupby_segiter_cgo_%d", time.Now().UnixNano())

	cmFactory := mock_segcore.NewTestChunkManagerFactory(paramtable.Get(), rootPath)
	cm, err := cmFactory.NewPersistentStorageChunkManager(ctx)
	require.NoError(t, err)
	defer cm.RemoveWithPrefix(ctx, rootPath)

	initcore.InitRemoteChunkManager(paramtable.Get())
	initcore.InitLocalChunkManager(rootPath)
	initcore.InitMmapManager(paramtable.Get(), 1)
	initcore.InitTieredStorage(paramtable.Get())
	initcore.InitLocalArrowFileSystem(rootPath)
	initcore.InitRemoteArrowFileSystem(paramtable.Get())

	schema := buildGBTestSchema()
	indexMeta := buildGBIndexMeta()

	mgr := segments.NewManager()
	mgr.Collection.PutOrRef(gbTestCollID, schema, indexMeta, &querypb.LoadMetaInfo{
		LoadType:     querypb.LoadType_LoadCollection,
		CollectionID: gbTestCollID,
		PartitionIDs: []int64{gbTestPartID},
	})
	defer mgr.Collection.Unref(gbTestCollID, 1)

	loader := segments.NewLoader(ctx, mgr, cm)

	// seg1: rows 0..15 very close to q0=[0,...]; rows 16..23 far from q0 and moderately far from q1=[100,...].
	// Row 0 (pk=1000) will be deleted via MVCC Delete(ts=200) to verify MVCC filtering.
	seg1Rows := []gbTestRow{
		{pk: 1000, grpI64: gbInt64Ptr(10), grpStr: gbStringPtr("a"), payload: "s1-deleted", vec: makeGBVec(0.05)},
		{pk: 1001, grpI64: gbInt64Ptr(10), grpStr: gbStringPtr("a"), payload: "s1-g10-1", vec: makeGBVec(0.10)},
		{pk: 1002, grpI64: gbInt64Ptr(10), grpStr: gbStringPtr("a"), payload: "s1-g10-2", vec: makeGBVec(0.20)},
		{pk: 1003, grpI64: gbInt64Ptr(10), grpStr: gbStringPtr("b"), payload: "s1-g10-3", vec: makeGBVec(0.30)},
		{pk: 1004, grpI64: gbInt64Ptr(10), grpStr: gbStringPtr("b"), payload: "s1-g10-4", vec: makeGBVec(0.40)},
		// Group 11: single row across entire collection (under-filled when group_size=3).
		{pk: 1005, grpI64: gbInt64Ptr(11), grpStr: nil, payload: "s1-g11-only", vec: makeGBVec(0.50)},
		// Group 20: 2 rows in seg1, 2 more rows in seg2 (cross-segment group fill).
		{pk: 1006, grpI64: gbInt64Ptr(20), grpStr: gbStringPtr("x"), payload: "s1-g20-1", vec: makeGBVec(0.60)},
		{pk: 1007, grpI64: gbInt64Ptr(20), grpStr: gbStringPtr("x"), payload: "s1-g20-2", vec: makeGBVec(0.70)},
		// NULL grp_i64 rows with non-null and null grp_str.
		{pk: 1008, grpI64: nil, grpStr: gbStringPtr("n"), payload: "s1-null-n1", vec: makeGBVec(0.80)},
		{pk: 1009, grpI64: nil, grpStr: nil, payload: "s1-null-null", vec: makeGBVec(0.90)},
		{pk: 1010, grpI64: gbInt64Ptr(30), grpStr: gbStringPtr("c"), payload: "s1-g30-1", vec: makeGBVec(1.00)},
		{pk: 1011, grpI64: gbInt64Ptr(30), grpStr: gbStringPtr("c"), payload: "s1-g30-2", vec: makeGBVec(1.10)},
		{pk: 1012, grpI64: gbInt64Ptr(30), grpStr: gbStringPtr("c"), payload: "s1-g30-3", vec: makeGBVec(1.20)},
		{pk: 1013, grpI64: gbInt64Ptr(40), grpStr: gbStringPtr("d"), payload: "s1-g40-1", vec: makeGBVec(1.30)},
		{pk: 1014, grpI64: gbInt64Ptr(50), grpStr: gbStringPtr("e"), payload: "s1-g50-1", vec: makeGBVec(1.40)},
		{pk: 1015, grpI64: gbInt64Ptr(60), grpStr: gbStringPtr("f"), payload: "s1-g60-1", vec: makeGBVec(1.50)},
		// Far from q1=[100,...] compared to seg2's near-q1 rows (distance 20..27 vs 0.1..1.5).
		{pk: 1016, grpI64: gbInt64Ptr(70), grpStr: gbStringPtr("q1a"), payload: "s1-far-1", vec: makeGBVec(80.0)},
		{pk: 1017, grpI64: gbInt64Ptr(71), grpStr: gbStringPtr("q1b"), payload: "s1-far-2", vec: makeGBVec(79.0)},
		{pk: 1018, grpI64: gbInt64Ptr(72), grpStr: gbStringPtr("q1c"), payload: "s1-far-3", vec: makeGBVec(78.0)},
		{pk: 1019, grpI64: gbInt64Ptr(73), grpStr: gbStringPtr("q1d"), payload: "s1-far-4", vec: makeGBVec(77.0)},
		{pk: 1020, grpI64: gbInt64Ptr(74), grpStr: gbStringPtr("q1e"), payload: "s1-far-5", vec: makeGBVec(76.0)},
		{pk: 1021, grpI64: gbInt64Ptr(75), grpStr: gbStringPtr("q1f"), payload: "s1-far-6", vec: makeGBVec(75.0)},
		{pk: 1022, grpI64: gbInt64Ptr(76), grpStr: gbStringPtr("q1g"), payload: "s1-far-7", vec: makeGBVec(74.0)},
		{pk: 1023, grpI64: gbInt64Ptr(77), grpStr: gbStringPtr("q1h"), payload: "s1-far-8", vec: makeGBVec(73.0)},
	}

	// seg2: rows 0..15 very close to q1=[100,...]; rows 16..23 moderately far from q0=[0,...] (20..27).
	seg2Rows := []gbTestRow{
		{pk: 2000, grpI64: gbInt64Ptr(80), grpStr: gbStringPtr("p"), payload: "s2-g80-1", vec: makeGBVec(99.90)},
		{pk: 2001, grpI64: gbInt64Ptr(80), grpStr: gbStringPtr("p"), payload: "s2-g80-2", vec: makeGBVec(99.80)},
		{pk: 2002, grpI64: gbInt64Ptr(81), grpStr: gbStringPtr("q"), payload: "s2-g81-1", vec: makeGBVec(99.70)},
		{pk: 2003, grpI64: gbInt64Ptr(82), grpStr: nil, payload: "s2-g82-1", vec: makeGBVec(99.60)},
		{pk: 2004, grpI64: gbInt64Ptr(83), grpStr: gbStringPtr("r"), payload: "s2-g83-1", vec: makeGBVec(99.50)},
		{pk: 2005, grpI64: gbInt64Ptr(84), grpStr: gbStringPtr("s"), payload: "s2-g84-1", vec: makeGBVec(99.40)},
		{pk: 2006, grpI64: nil, grpStr: gbStringPtr("t"), payload: "s2-null-1", vec: makeGBVec(99.30)},
		{pk: 2007, grpI64: gbInt64Ptr(85), grpStr: gbStringPtr("u"), payload: "s2-g85-1", vec: makeGBVec(99.20)},
		{pk: 2008, grpI64: gbInt64Ptr(86), grpStr: gbStringPtr("v"), payload: "s2-g86-1", vec: makeGBVec(99.10)},
		{pk: 2009, grpI64: gbInt64Ptr(87), grpStr: gbStringPtr("w"), payload: "s2-g87-1", vec: makeGBVec(99.00)},
		{pk: 2010, grpI64: gbInt64Ptr(88), grpStr: gbStringPtr("x"), payload: "s2-g88-1", vec: makeGBVec(98.90)},
		{pk: 2011, grpI64: gbInt64Ptr(89), grpStr: gbStringPtr("y"), payload: "s2-g89-1", vec: makeGBVec(98.80)},
		{pk: 2012, grpI64: gbInt64Ptr(90), grpStr: gbStringPtr("z"), payload: "s2-g90-1", vec: makeGBVec(98.70)},
		{pk: 2013, grpI64: gbInt64Ptr(91), grpStr: gbStringPtr("aa"), payload: "s2-g91-1", vec: makeGBVec(98.60)},
		{pk: 2014, grpI64: gbInt64Ptr(92), grpStr: gbStringPtr("bb"), payload: "s2-g92-1", vec: makeGBVec(98.50)},
		{pk: 2015, grpI64: gbInt64Ptr(93), grpStr: gbStringPtr("cc"), payload: "s2-g93-1", vec: makeGBVec(98.40)},
		// Farther from q0 than seg1's near-q0 rows, including cross-segment hits for group 20 & NULL.
		{pk: 2016, grpI64: gbInt64Ptr(20), grpStr: gbStringPtr("x"), payload: "s2-g20-3", vec: makeGBVec(20.0)},
		{pk: 2017, grpI64: gbInt64Ptr(20), grpStr: gbStringPtr("x"), payload: "s2-g20-4", vec: makeGBVec(21.0)},
		{pk: 2018, grpI64: nil, grpStr: gbStringPtr("n"), payload: "s2-null-n2", vec: makeGBVec(22.0)},
		{pk: 2019, grpI64: gbInt64Ptr(94), grpStr: gbStringPtr("dd"), payload: "s2-far-4", vec: makeGBVec(23.0)},
		{pk: 2020, grpI64: gbInt64Ptr(95), grpStr: gbStringPtr("ee"), payload: "s2-far-5", vec: makeGBVec(24.0)},
		{pk: 2021, grpI64: gbInt64Ptr(96), grpStr: gbStringPtr("ff"), payload: "s2-far-6", vec: makeGBVec(25.0)},
		{pk: 2022, grpI64: gbInt64Ptr(97), grpStr: gbStringPtr("gg"), payload: "s2-far-7", vec: makeGBVec(26.0)},
		{pk: 2023, grpI64: gbInt64Ptr(98), grpStr: gbStringPtr("hh"), payload: "s2-far-8", vec: makeGBVec(27.0)},
	}

	// seg3: unindexed sealed segment (forces ErrSegcoreUnsupported -> Batch fallback).
	seg3Rows := []gbTestRow{
		{pk: 3000, grpI64: gbInt64Ptr(10), grpStr: gbStringPtr("a"), payload: "s3-unidx-1", vec: makeGBVec(0.15)},
		{pk: 3001, grpI64: gbInt64Ptr(12), grpStr: gbStringPtr("u"), payload: "s3-unidx-2", vec: makeGBVec(0.25)},
		{pk: 3002, grpI64: gbInt64Ptr(13), grpStr: gbStringPtr("v"), payload: "s3-unidx-3", vec: makeGBVec(0.35)},
		{pk: 3003, grpI64: gbInt64Ptr(14), grpStr: gbStringPtr("w"), payload: "s3-unidx-4", vec: makeGBVec(0.45)},
	}

	loadSealed := func(segID int64, rows []gbTestRow, withHNSW bool) segments.Segment {
		insertData, vecs := buildGBInsertData(rows)
		binlogs, statslogs, err := mock_segcore.SaveBinLogWithData(ctx, gbTestCollID, gbTestPartID, segID, insertData, schema, cm)
		require.NoError(t, err)
		info := &querypb.SegmentLoadInfo{
			SegmentID:     segID,
			PartitionID:   gbTestPartID,
			CollectionID:  gbTestCollID,
			BinlogPaths:   binlogs,
			Statslogs:     statslogs,
			NumOfRows:     int64(len(rows)),
			InsertChannel: gbTestChannel,
		}
		if withHNSW {
			info.IndexInfos = []*querypb.FieldIndexInfo{saveGBHNSWIndex(t, cm, segID, vecs)}
		}
		loaded, err := loader.Load(ctx, gbTestCollID, segments.SegmentTypeSealed, 0, info)
		require.NoError(t, err)
		require.Len(t, loaded, 1)
		return loaded[0]
	}

	const (
		seg1ID = int64(101)
		seg2ID = int64(102)
		seg3ID = int64(103)
	)
	seg1 := loadSealed(seg1ID, seg1Rows, true)
	seg2 := loadSealed(seg2ID, seg2Rows, true)
	_ = loadSealed(seg3ID, seg3Rows, false)
	defer func() {
		mgr.Segment.Remove(ctx, seg1ID, querypb.DataScope_All)
		mgr.Segment.Remove(ctx, seg2ID, querypb.DataScope_All)
		mgr.Segment.Remove(ctx, seg3ID, querypb.DataScope_All)
	}()

	// Delete pk=1000 (closest to q0) on seg1 at ts=200 < mvcc=500.
	delPKs := storage.NewInt64PrimaryKeys(1)
	delPKs.AppendRaw(1000)
	require.NoError(t, seg1.Delete(ctx, delPKs, []typeutil.Timestamp{200}))
	require.True(t, seg1.ExistIndex(gbFieldVec))
	require.True(t, seg2.ExistIndex(gbFieldVec))

	sched := scheduler.NewScheduler(paramtable.Get().QueryNodeCfg.SchedulePolicyName.GetValue())
	sched.Start()
	defer sched.Stop()

	node := &QueryNode{
		lifetime:  lifetime.NewLifetime(commonpb.StateCode_Healthy),
		manager:   mgr,
		scheduler: sched,
		serverID:  1,
	}
	localWorker := NewLocalWorker(node)

	setBatchSize := func(v string) func() {
		old := paramtable.Get().QueryNodeCfg.GroupBySegmentIteratorBatchSize.SwapTempValue(v)
		return func() {
			paramtable.Get().QueryNodeCfg.GroupBySegmentIteratorBatchSize.SwapTempValue(old)
		}
	}

	runBatch := func(req *querypb.SearchRequest) *schemapb.SearchResultData {
		resp, err := node.SearchSegments(ctx, req)
		require.NoError(t, err)
		return decodeSearchResultsData(t, resp)
	}

	q0 := makeGBVec(0.0)
	q1 := makeGBVec(100.0)

	t.Run("GroupSize1SingleFieldMatchesBatchAndStopsEarly", func(t *testing.T) {
		defer setBatchSize("2")()
		req := makeGBSearchRequest(t, gbRequestOpts{
			segIDs:          []int64{seg1ID, seg2ID},
			queries:         [][]float32{q0},
			topK:            4,
			groupByFieldIDs: []int64{gbFieldGrpI64},
			groupSize:       1,
			outputFieldIDs:  []int64{gbFieldPayload},
		})
		want := runBatch(req)
		require.NotContains(t, want.GetIds().GetIntId().GetData(), int64(1000), "MVCC deleted pk=1000 must be filtered out")

		stream, err := localWorker.SearchSegmentsStream(ctx, req, 1<<20)
		require.NoError(t, err)
		defer stream.Close()
		got, first, _ := drainSearchStream(t, stream)
		assert.Equal(t, metric.L2, first.GetMetricType())
		assert.Equal(t, map[string]uint64{gbTestChannel: gbTestMVCC}, first.GetChannelsMvcc())
		assertGroupBySearchDataEqual(t, want, got, []int64{gbFieldGrpI64})

		// Verify seg2 stops after 1 pull directly via LocalSegment.OpenGroupBySegmentIterator.
		coll := mgr.Collection.Get(gbTestCollID)
		cReq, err := coll.NewSearchRequest(req, req.GetReq().GetPlaceholderGroup())
		require.NoError(t, err)
		defer cReq.Delete()

		openCounting := func(seg segments.Segment) (*groupBySegmentIteratorStream, *atomic.Int64) {
			it, unpin, openErr := seg.(*segments.LocalSegment).OpenGroupBySegmentIterator(ctx, cReq, 4, 2)
			require.NoError(t, openErr)
			pulls := &atomic.Int64{}
			minQ := &atomic.Int64{}
			s := &groupBySegmentIteratorStream{minQueryIdx: minQ}
			s.SegmentIterator = reduce.NewSegmentIterator(ctx, func(pCtx context.Context) (*internalpb.SearchResults, error) {
				chunk, nextErr := it.Next(pCtx, minQ.Load())
				if nextErr != nil {
					return nil, nextErr
				}
				pulls.Add(1)
				return &internalpb.SearchResults{
					Status:     merr.Success(),
					MetricType: metric.L2,
					NumQueries: 1,
					TopK:       4,
					ResultData: chunk.ResultData,
				}, nil
			}, func() error {
				err := it.Close()
				unpin()
				return err
			}, nil)
			return s, pulls
		}

		c1, pulls1 := openCounting(seg1)
		c2, pulls2 := openCounting(seg2)
		reducer := searchreducestream.NewShardReduceStream(
			&internalpb.SearchRequest{Nq: 1, Topk: 4, GroupByFieldId: gbFieldGrpI64, GroupSize: 1},
			[]searchreducestream.ReduceStream{c1, c2},
			schemapb.DataType_Int64,
			1<<20,
			1<<20,
		)
		defer reducer.Close()
		directGot, _, _ := drainSearchStream(t, reducer)
		assertGroupBySearchDataEqual(t, want, directGot, []int64{gbFieldGrpI64})
		assert.Equal(t, int64(2), pulls1.Load(), "winning segment pulls 2 batches of 2 for topK=4")
		assert.Equal(t, int64(1), pulls2.Load(), "losing segment must early-stop after 1 pull")
	})

	t.Run("GroupSizeGt1NonStrictMatchesBatch", func(t *testing.T) {
		defer setBatchSize("3")()
		req := makeGBSearchRequest(t, gbRequestOpts{
			segIDs:          []int64{seg1ID, seg2ID},
			queries:         [][]float32{q0},
			topK:            4,
			groupByFieldIDs: []int64{gbFieldGrpI64},
			groupSize:       3,
			strictGroupSize: false,
			outputFieldIDs:  []int64{gbFieldPayload},
		})
		want := runBatch(req)
		stream, err := localWorker.SearchSegmentsStream(ctx, req, 1<<20)
		require.NoError(t, err)
		defer stream.Close()
		got, _, _ := drainSearchStream(t, stream)
		assertGroupBySearchDataEqual(t, want, got, []int64{gbFieldGrpI64})
	})

	t.Run("MultiFieldNullableGroupByMatchesBatch", func(t *testing.T) {
		defer setBatchSize("2")()
		req := makeGBSearchRequest(t, gbRequestOpts{
			segIDs:          []int64{seg1ID, seg2ID},
			queries:         [][]float32{q0},
			topK:            5,
			groupByFieldIDs: []int64{gbFieldGrpI64, gbFieldGrpStr},
			groupSize:       2,
			strictGroupSize: false,
			outputFieldIDs:  []int64{gbFieldPayload},
		})
		want := runBatch(req)
		stream, err := localWorker.SearchSegmentsStream(ctx, req, 1<<20)
		require.NoError(t, err)
		defer stream.Close()
		got, _, _ := drainSearchStream(t, stream)
		assertGroupBySearchDataEqual(t, want, got, []int64{gbFieldGrpI64, gbFieldGrpStr})
	})

	t.Run("MultiQuerySkipToQueryMatchesBatch", func(t *testing.T) {
		defer setBatchSize("2")()
		req := makeGBSearchRequest(t, gbRequestOpts{
			segIDs:          []int64{seg1ID, seg2ID},
			queries:         [][]float32{q0, q1},
			topK:            3,
			groupByFieldIDs: []int64{gbFieldGrpI64},
			groupSize:       1,
			outputFieldIDs:  []int64{gbFieldPayload},
		})
		want := runBatch(req)
		stream, err := localWorker.SearchSegmentsStream(ctx, req, 1<<20)
		require.NoError(t, err)
		defer stream.Close()
		got, _, _ := drainSearchStream(t, stream)
		assertGroupBySearchDataEqual(t, want, got, []int64{gbFieldGrpI64})
	})

	t.Run("PreFilterSubsetAndZeroMatch", func(t *testing.T) {
		defer setBatchSize("2")()
		for _, tc := range []struct {
			name string
			pred *planpb.Expr
		}{
			{name: "subset", pred: makeGrpI64RangePredicate(planpb.OpType_GreaterEqual, 20)},
			{name: "empty", pred: makeGrpI64RangePredicate(planpb.OpType_GreaterThan, 999999)},
		} {
			t.Run(tc.name, func(t *testing.T) {
				req := makeGBSearchRequest(t, gbRequestOpts{
					segIDs:          []int64{seg1ID, seg2ID},
					queries:         [][]float32{q0},
					topK:            4,
					groupByFieldIDs: []int64{gbFieldGrpI64},
					groupSize:       2,
					outputFieldIDs:  []int64{gbFieldPayload},
					predicates:      tc.pred,
				})
				want := runBatch(req)
				stream, err := localWorker.SearchSegmentsStream(ctx, req, 1<<20)
				require.NoError(t, err)
				defer stream.Close()
				got, _, _ := drainSearchStream(t, stream)
				assertGroupBySearchDataEqual(t, want, got, []int64{gbFieldGrpI64})
			})
		}
	})

	t.Run("RemoteSearchSegmentsStreamGRPCMultiChunk", func(t *testing.T) {
		defer setBatchSize("2")()
		req := makeGBSearchRequest(t, gbRequestOpts{
			segIDs:          []int64{seg1ID, seg2ID},
			queries:         [][]float32{q0, q1},
			topK:            3,
			groupByFieldIDs: []int64{gbFieldGrpI64},
			groupSize:       2,
			outputFieldIDs:  []int64{gbFieldPayload},
		})
		want := runBatch(req)

		listener := bufconn.Listen(1 << 20)
		grpcServer := grpc.NewServer()
		querypb.RegisterQueryNodeServer(grpcServer, node)
		go grpcServer.Serve(listener)
		defer grpcServer.Stop()

		conn, err := grpc.NewClient("passthrough:///querynode",
			grpc.WithTransportCredentials(insecure.NewCredentials()),
			grpc.WithContextDialer(func(dialCtx context.Context, _ string) (net.Conn, error) {
				return listener.DialContext(dialCtx)
			}))
		require.NoError(t, err)
		defer conn.Close()

		client := querypb.NewQueryNodeClient(conn)
		// chunkBytes=1 forces one hit per chunk across gRPC SearchSegmentsStream.
		workerStream, err := searchreducestream.OpenWorkerSearchStream(ctx, client, req, 1)
		require.NoError(t, err)
		defer workerStream.Close()

		got, _, chunkCount := drainSearchStream(t, workerStream)
		assert.Greater(t, chunkCount, 1, "expected multi-chunk gRPC streaming with chunkBytes=1")
		assertGroupBySearchDataEqual(t, want, got, []int64{gbFieldGrpI64})
	})

	t.Run("FallbacksToBatchCleanly", func(t *testing.T) {
		t.Run("unindexed_sealed_segment", func(t *testing.T) {
			defer setBatchSize("2")()
			req := makeGBSearchRequest(t, gbRequestOpts{
				segIDs:          []int64{seg1ID, seg3ID},
				queries:         [][]float32{q0},
				topK:            4,
				groupByFieldIDs: []int64{gbFieldGrpI64},
				groupSize:       1,
				outputFieldIDs:  []int64{gbFieldPayload},
			})
			rs, used, err := node.openGroupBySearchSegmentsStream(ctx, req, 1<<20)
			require.NoError(t, err)
			require.False(t, used, "unindexed sealed segment must return ErrSegcoreUnsupported -> fallback")
			require.Nil(t, rs)

			want := runBatch(req)
			stream, err := localWorker.SearchSegmentsStream(ctx, req, 1<<20)
			require.NoError(t, err)
			defer stream.Close()
			got, _, _ := drainSearchStream(t, stream)
			assertGroupBySearchDataEqual(t, want, got, []int64{gbFieldGrpI64})
		})

		t.Run("strict_group_size_true", func(t *testing.T) {
			defer setBatchSize("2")()
			req := makeGBSearchRequest(t, gbRequestOpts{
				segIDs:          []int64{seg1ID, seg2ID},
				queries:         [][]float32{q0},
				topK:            3,
				groupByFieldIDs: []int64{gbFieldGrpI64},
				groupSize:       2,
				strictGroupSize: true,
			})
			rs, used, err := node.openGroupBySearchSegmentsStream(ctx, req, 1<<20)
			require.NoError(t, err)
			require.False(t, used)
			require.Nil(t, rs)

			want := runBatch(req)
			stream, err := localWorker.SearchSegmentsStream(ctx, req, 1<<20)
			require.NoError(t, err)
			defer stream.Close()
			got, _, _ := drainSearchStream(t, stream)
			assertGroupBySearchDataEqual(t, want, got, []int64{gbFieldGrpI64})
		})

		t.Run("disabled_by_default_config", func(t *testing.T) {
			defer setBatchSize("0")()
			req := makeGBSearchRequest(t, gbRequestOpts{
				segIDs:          []int64{seg1ID, seg2ID},
				queries:         [][]float32{q0},
				topK:            3,
				groupByFieldIDs: []int64{gbFieldGrpI64},
				groupSize:       1,
			})
			rs, used, err := node.openGroupBySearchSegmentsStream(ctx, req, 1<<20)
			require.NoError(t, err)
			require.False(t, used)
			require.Nil(t, rs)
		})
	})

	t.Run("StrictGroupTwoRoundEndToEndCGO", func(t *testing.T) {
		defer setBatchSize("2")()

		listener := bufconn.Listen(1 << 20)
		grpcServer := grpc.NewServer()
		querypb.RegisterQueryNodeServer(grpcServer, node)
		go grpcServer.Serve(listener)
		defer grpcServer.Stop()

		conn, err := grpc.NewClient("passthrough:///querynode-phase3",
			grpc.WithTransportCredentials(insecure.NewCredentials()),
			grpc.WithContextDialer(func(dialCtx context.Context, _ string) (net.Conn, error) {
				return listener.DialContext(dialCtx)
			}))
		require.NoError(t, err)
		defer conn.Close()
		client := querypb.NewQueryNodeClient(conn)

		// 1. Round 1 over gRPC with strict-group-phase1-only + pull credits on indexed segments.
		round1Req := makeGBSearchRequest(t, gbRequestOpts{
			segIDs:          []int64{seg1ID, seg2ID},
			queries:         [][]float32{q0},
			topK:            3,
			groupByFieldIDs: []int64{gbFieldGrpI64},
			groupSize:       3,
			strictGroupSize: true,
			outputFieldIDs:  []int64{gbFieldPayload},
		})
		round1Req.EnableExprCache = true
		r1Ctx := searchreducestream.WithPullCredits(searchreducestream.WithStrictGroupPhase1Only(ctx))
		r1Stream, err := searchreducestream.OpenWorkerSearchStream(r1Ctx, client, round1Req, 1)
		require.NoError(t, err)
		defer r1Stream.Close()

		meta, ok := r1Stream.(searchreducestream.StrictGroupPhase1Meta)
		require.True(t, ok)
		require.True(t, meta.StrictGroupPhase1Supported(), "worker must send strict-group-phase1: supported header")

		r1Data, _, _ := drainSearchStream(t, r1Stream)
		require.NotNil(t, r1Data)
		require.False(t, meta.StrictGroupPhase1Truncated())

		gbField := reduce.FindGroupByFieldData(r1Data, gbFieldGrpI64, true)
		require.NotNil(t, gbField)
		gbIter := typeutil.GetDataIterator(gbField)
		seenGroups := make(map[any]int)
		for row := range r1Data.GetScores() {
			seenGroups[reduce.NormalizeScalar(gbIter(row))]++
		}
		require.Equal(t, 3, len(seenGroups), "Round 1 must discover exactly topK=3 distinct groups")

		// 2. Round 1 candidate-budget truncation trailer over gRPC (both lazy SegmentIterator and Batch fallback).
		t.Run("truncation_trailer_lazy_and_batch", func(t *testing.T) {
			// Load a 30-row sealed indexed segment and a 30-row sealed unindexed segment
			// with only 2 distinct groups (100, 101). Request topK=5, groupSize=2,
			// weight=1 -> phase1 budget = 10 (< 30 rows) while distinct groups = 2 < 5,
			// so both lazy SegmentIterator and Batch MUST truncate and set the trailer.
			truncRows := make([]gbTestRow, 30)
			for i := range truncRows {
				g := int64(100 + (i % 2))
				truncRows[i] = gbTestRow{
					pk:      4000 + int64(i),
					grpI64:  gbInt64Ptr(g),
					grpStr:  gbStringPtr(fmt.Sprintf("tg-%d", i%2)),
					payload: fmt.Sprintf("trunc-%d", i),
					vec:     makeGBVec(float32(i) * 0.1),
				}
			}
			const (
				seg4IdxID   = int64(104)
				seg5UnidxID = int64(105)
			)
			_ = loadSealed(seg4IdxID, truncRows, true)
			_ = loadSealed(seg5UnidxID, truncRows, false)
			defer func() {
				mgr.Segment.Remove(ctx, seg4IdxID, querypb.DataScope_All)
				mgr.Segment.Remove(ctx, seg5UnidxID, querypb.DataScope_All)
			}()

			for _, tc := range []struct {
				name   string
				segIDs []int64
			}{
				{name: "lazy_indexed", segIDs: []int64{seg4IdxID}},
				{name: "batch_unindexed", segIDs: []int64{seg5UnidxID}},
			} {
				t.Run(tc.name, func(t *testing.T) {
					truncReq := makeGBSearchRequest(t, gbRequestOpts{
						segIDs:          tc.segIDs,
						queries:         [][]float32{q0},
						topK:            5,
						groupByFieldIDs: []int64{gbFieldGrpI64},
						groupSize:       2,
						strictGroupSize: true,
						searchParams:    `{"ef": 64, "strict_group_strategy": "per_group", "strict_group_phase1_candidate_weight": 1}`,
					})
					tStream, err := searchreducestream.OpenWorkerSearchStream(searchreducestream.WithStrictGroupPhase1Only(ctx), client, truncReq, 1<<20)
					require.NoError(t, err)
					defer tStream.Close()
					tMeta, ok := tStream.(searchreducestream.StrictGroupPhase1Meta)
					require.True(t, ok)
					require.True(t, tMeta.StrictGroupPhase1Supported())
					_, _, _ = drainSearchStream(t, tStream)
					require.True(t, tMeta.StrictGroupPhase1Truncated(), "exhausted phase1 budget must set strict-group-phase1-truncated trailer")
				})
			}
		})

		// 3. Round 2 unary SearchSegments with strict_group_backfill over both indexed and unindexed segments.
		round2Req := makeGBSearchRequest(t, gbRequestOpts{
			segIDs:          []int64{seg1ID, seg2ID, seg3ID},
			queries:         [][]float32{q0},
			topK:            3,
			groupByFieldIDs: []int64{gbFieldGrpI64},
			groupSize:       3,
			strictGroupSize: true,
			searchParams:    `{"ef": 64, "strict_group_strategy": "per_group", "strict_group_backfill": {"per_group_topk": 3, "keys": [10, 20, 99999]}}`,
			outputFieldIDs:  []int64{gbFieldPayload},
		})
		round2Req.EnableExprCache = true
		r2Resp, err := client.SearchSegments(ctx, round2Req)
		require.NoError(t, err)
		r2Data := decodeSearchResultsData(t, r2Resp)
		require.NotNil(t, r2Data)

		r2GB := reduce.FindGroupByFieldData(r2Data, gbFieldGrpI64, true)
		require.NotNil(t, r2GB)
		r2Iter := typeutil.GetDataIterator(r2GB)
		r2Counts := make(map[int64]int)
		for row := range r2Data.GetScores() {
			g, ok := reduce.NormalizeScalar(r2Iter(row)).(int64)
			require.True(t, ok)
			r2Counts[g]++
		}
		assert.Equal(t, 3, r2Counts[10], "group 10 must be backfilled to group_size=3")
		assert.Equal(t, 3, r2Counts[20], "group 20 must be backfilled to group_size=3")
		assert.Zero(t, r2Counts[99999], "absent group 99999 must be skipped")
	})
}
