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
	"math"
	"slices"
	"sort"
	"sync"
	"time"

	"github.com/cockroachdb/errors"
	"github.com/tidwall/gjson"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/proxy/shardclient"
	"github.com/milvus-io/milvus/internal/types"
	"github.com/milvus-io/milvus/internal/util/reduce"
	searchreducestream "github.com/milvus-io/milvus/internal/util/searchutil/reduce_stream"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/resource"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// errFallbackTwoRoundStrictGroup signals that Round 2 backfill hit an
// unsupported segment (e.g., missing raw scalar column for BuildGroupOffsets)
// and Proxy should fall back cleanly to standard Batch execution.
var errFallbackTwoRoundStrictGroup = errors.New("fallback two-round strict group search to batch")

func isSupportedTwoRoundStrictGroupFieldType(dt schemapb.DataType) bool {
	switch dt {
	case schemapb.DataType_Bool,
		schemapb.DataType_Int8,
		schemapb.DataType_Int16,
		schemapb.DataType_Int32,
		schemapb.DataType_Int64,
		schemapb.DataType_Timestamptz,
		schemapb.DataType_VarChar:
		return true
	default:
		return false
	}
}

func (t *SearchTask) singleStrictGroupByFieldID() (int64, bool) {
	if len(t.queryInfos) != 1 || t.queryInfos[0] == nil {
		return 0, false
	}
	qi := t.queryInfos[0]
	ids := qi.GetGroupByFieldIds()
	if len(ids) > 1 {
		return 0, false
	}
	if len(ids) == 1 {
		return ids[0], ids[0] > 0
	}
	if id := qi.GetGroupByFieldId(); id > 0 {
		return id, true
	}
	return 0, false
}

// canUseTwoRoundStrictGroup reports whether this SearchTask is eligible for
// Phase 3 Proxy-orchestrated two-round strict_group_size execution.
func (t *SearchTask) canUseTwoRoundStrictGroup() bool {
	if !paramtable.Get().ProxyCfg.EnableTwoRoundStrictGroup.GetAsBool() {
		return false
	}
	if t.SearchRequest == nil || t.GetIsAdvanced() || len(t.GetSubReqs()) > 0 {
		return false
	}
	if t.GetNq() != 1 || t.GetTopk() <= 0 || t.GetGroupSize() <= 1 {
		return false
	}
	if t.isIterator || t.GetIsRecallEvaluation() || len(t.GetSerializedExprPlan()) == 0 {
		return false
	}
	if t.request != nil && len(t.request.GetFunctionChains()) > 0 {
		return false
	}
	if len(t.queryInfos) != 1 || t.queryInfos[0] == nil {
		return false
	}
	qi := t.queryInfos[0]
	if !qi.GetStrictGroupSize() || qi.GetSearchIteratorV2Info() != nil {
		return false
	}
	if gjson.Get(qi.GetSearchParams(), radiusKey).Exists() || gjson.Get(qi.GetSearchParams(), rangeFilterKey).Exists() {
		return false
	}
	gbFieldID, ok := t.singleStrictGroupByFieldID()
	if !ok {
		return false
	}
	if t.schema != nil && t.schema.CollectionSchema != nil {
		if vecField := typeutil.GetField(t.schema.CollectionSchema, t.GetFieldId()); vecField != nil &&
			vecField.GetDataType() == schemapb.DataType_ArrayOfVector {
			return false
		}
		gbField := typeutil.GetField(t.schema.CollectionSchema, gbFieldID)
		if gbField == nil || !isSupportedTwoRoundStrictGroupFieldType(gbField.GetDataType()) {
			return false
		}
	}
	return true
}

func (t *SearchTask) executeTwoRoundStrictGroupAttempt(
	ctx context.Context,
	workload shardclient.CollectionWorkLoad,
	pkType schemapb.DataType,
	chunkBytes int64,
	pullCredits bool,
) (bool, error) {
	gbFieldID, ok := t.singleStrictGroupByFieldID()
	if !ok {
		return t.executeSearchStreamAttempt(ctx, workload, pkType, chunkBytes, pullCredits)
	}

	round1Start := time.Now()
	round1Ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)

	var mu sync.Mutex
	var streams []searchreducestream.ReduceStream
	round1Workload := workload
	round1Workload.CancelOnFailure = cancel
	round1Workload.OverloadRetryable = true
	round1Workload.Exec = func(execCtx context.Context, nodeID int64, qn types.QueryNodeClient, channel string) error {
		execCtx = searchreducestream.WithStrictGroupPhase1Only(execCtx)
		if pullCredits {
			execCtx = searchreducestream.WithPullCredits(execCtx)
		}
		stream, err := t.openSearchStream(execCtx, qn, nodeID, channel, int32(min(chunkBytes, math.MaxInt32)))
		if err != nil {
			return err
		}
		mu.Lock()
		streams = append(streams, stream)
		mu.Unlock()
		return nil
	}
	if err := t.executeSearch(round1Ctx, round1Workload); err != nil {
		if cause := context.Cause(round1Ctx); cause != nil && !errors.Is(cause, round1Ctx.Err()) {
			err = cause
		}
		for _, stream := range streams {
			_ = stream.Close()
		}
		return false, err
	}

	var round1Ms, round2Ms int64
	var lockedGroups, unfinishedCount int
	var allSupported, reachedGroupLimit, anyTruncated bool
	round2Action := "round1_failed"
	defer func() {
		mlog.Debug(ctx, "two-round strict group search done",
			mlog.Int64("collectionID", t.GetCollectionID()),
			mlog.Int64("topK", t.GetTopk()),
			mlog.Int64("offset", t.GetOffset()),
			mlog.Int64("groupSize", t.GetGroupSize()),
			mlog.Bool("pullCredits", pullCredits),
			mlog.Int("shards", len(streams)),
			mlog.Int64("remoteChunksConsumed", countConsumedRemoteChunks(streams)),
			mlog.Bool("allSupported", allSupported),
			mlog.Bool("reachedGroupLimit", reachedGroupLimit),
			mlog.Bool("anyTruncated", anyTruncated),
			mlog.Int("lockedGroups", lockedGroups),
			mlog.Int("unfinishedGroups", unfinishedCount),
			mlog.Int64("round1Ms", round1Ms),
			mlog.Int64("round2Ms", round2Ms),
			mlog.String("round2Action", round2Action),
		)
	}()

	allSupported = len(streams) > 0
	for _, stream := range streams {
		meta, ok := stream.(searchreducestream.StrictGroupPhase1Meta)
		if !ok || !meta.StrictGroupPhase1Supported() {
			allSupported = false
			break
		}
	}

	maxOutput := paramtable.Get().QuotaConfig.MaxOutputSize.GetAsInt64()
	if !allSupported {
		// Mixed-version rolling upgrade (or QN with strictGroupStrategy=original):
		// older/ineligible leaders already ran full local strict grouping. Consume
		// Round 1 as a normal ReduceStream and skip Round 2.
		result, err := consumeSearchResultStream(ctx, searchreducestream.NewReduceStream(t.SearchRequest, streams, pkType, maxOutput, int(chunkBytes)))
		round1Ms = time.Since(round1Start).Milliseconds()
		if err == nil {
			round2Action = "skip_unsupported"
		}
		if err == nil && t.resultBuf != nil {
			t.resultBuf.Insert(result)
		}
		return true, err
	}

	reducer := searchreducestream.NewStrictGroupPhase1ReduceStream(t.SearchRequest, streams, pkType, maxOutput, int(chunkBytes))
	round1Result, err := consumeSearchResultStream(ctx, reducer)
	round1Ms = time.Since(round1Start).Milliseconds()
	if err != nil {
		return true, err
	}
	reachedGroupLimit = reducer.ReachedGroupLimit()
	for _, stream := range streams {
		if meta, ok := stream.(searchreducestream.StrictGroupPhase1Meta); ok && meta.StrictGroupPhase1Truncated() {
			anyTruncated = true
			break
		}
	}

	lockedIndex, unfinishedKeys, err := extractUnfinishedStrictGroups(round1Result, gbFieldID, t.GetOffset(), t.GetGroupSize())
	if err != nil {
		return true, err
	}
	lockedGroups = len(lockedIndex)
	unfinishedCount = len(unfinishedKeys)
	if len(unfinishedKeys) == 0 || (!reachedGroupLimit && !anyTruncated) {
		if len(unfinishedKeys) == 0 {
			round2Action = "skip_all_filled"
		} else {
			round2Action = "skip_untruncated_eof"
		}
		if t.resultBuf != nil {
			t.resultBuf.Insert(round1Result)
		}
		return true, nil
	}

	round2Plan, err := buildStrictGroupBackfillPlan(t.GetSerializedExprPlan(), t.GetGroupSize(), unfinishedKeys)
	if err != nil {
		round2Action = "round2_plan_failed"
		return true, err
	}
	round2Start := time.Now()
	round2Results, err := t.executeStrictGroupBackfill(ctx, workload, round2Plan, int64(len(unfinishedKeys)), round1Result.GetChannelsMvcc())
	round2Ms = time.Since(round2Start).Milliseconds()
	if err != nil {
		if errors.Is(err, merr.ErrSegcoreUnsupported) {
			round2Action = "fallback_batch"
			return false, errFallbackTwoRoundStrictGroup
		}
		round2Action = "round2_failed"
		return true, err
	}

	merged, err := mergeTwoRoundStrictGroupResults(
		round1Result,
		round2Results,
		gbFieldID,
		t.GetTopk(),
		t.GetOffset(),
		t.GetGroupSize(),
		pkType,
		lockedIndex,
	)
	if err != nil {
		round2Action = "round2_merge_failed"
		return true, err
	}
	round2Action = "executed"
	if t.resultBuf != nil {
		t.resultBuf.Insert(merged)
	}
	return true, nil
}

func decodeSearchResultPayload(res *internalpb.SearchResults) (*schemapb.SearchResultData, error) {
	if res == nil {
		return nil, nil
	}
	if res.GetResultData() != nil {
		return res.GetResultData(), nil
	}
	if len(res.GetSlicedBlob()) == 0 {
		return nil, nil
	}
	data := &schemapb.SearchResultData{}
	if err := resource.UnmarshalSearchResultData(res.GetSlicedBlob(), data); err != nil {
		return nil, err
	}
	return data, nil
}

// extractUnfinishedStrictGroups inspects Round 1's discovery-ordered hits,
// returns the locked global group ordinal map (0 .. len(locked)-1) and the
// slice of unfinished group keys U at ordinal >= offset with count < groupSize.
func extractUnfinishedStrictGroups(
	round1Result *internalpb.SearchResults,
	gbFieldID int64,
	offset int64,
	groupSize int64,
) (map[any]int, []any, error) {
	data, err := decodeSearchResultPayload(round1Result)
	if err != nil {
		return nil, nil, err
	}
	if data == nil || len(data.GetScores()) == 0 {
		return nil, nil, nil
	}
	gbField := reduce.FindGroupByFieldData(data, gbFieldID, true)
	if gbField == nil {
		return nil, nil, merr.WrapErrParameterInvalidMsg("group-by field %d missing from strict group Round 1 result", gbFieldID)
	}
	iter := typeutil.GetDataIterator(gbField)

	type groupStat struct {
		key   any
		count int64
	}
	lockedIndex := make(map[any]int)
	var locked []groupStat
	for row := range data.GetScores() {
		key := reduce.NormalizeScalar(iter(row))
		idx, ok := lockedIndex[key]
		if !ok {
			idx = len(locked)
			lockedIndex[key] = idx
			locked = append(locked, groupStat{key: key})
		}
		locked[idx].count++
	}

	start := int(max(int64(0), offset))
	if start >= len(locked) {
		return lockedIndex, nil, nil
	}
	unfinished := make([]any, 0, len(locked)-start)
	for i := start; i < len(locked); i++ {
		if locked[i].count < groupSize {
			unfinished = append(unfinished, locked[i].key)
		}
	}
	return lockedIndex, unfinished, nil
}

type strictGroupBackfillPayload struct {
	PerGroupTopK int64 `json:"per_group_topk"`
	Keys         []any `json:"keys"`
}

func buildStrictGroupBackfillPlan(basePlanBytes []byte, perGroupTopK int64, keys []any) ([]byte, error) {
	var planNode planpb.PlanNode
	if err := proto.Unmarshal(basePlanBytes, &planNode); err != nil {
		return nil, merr.WrapErrParameterInvalidMsg("unmarshal search plan for strict group backfill: %s", err)
	}
	vecAnns := planNode.GetVectorAnns()
	if vecAnns == nil || vecAnns.GetQueryInfo() == nil {
		return nil, merr.WrapErrParameterInvalidMsg("missing vector_anns query_info for strict group backfill")
	}
	qi := vecAnns.GetQueryInfo()
	rawParams := qi.GetSearchParams()
	if rawParams == "" {
		rawParams = "{}"
	}
	var params map[string]json.RawMessage
	if err := json.Unmarshal([]byte(rawParams), &params); err != nil {
		return nil, merr.WrapErrParameterInvalidMsg("invalid search params for strict group backfill: %s", err)
	}
	if params == nil {
		params = make(map[string]json.RawMessage)
	}
	delete(params, common.StrictGroupPhase1OnlyKey)
	backfillJSON, err := json.Marshal(strictGroupBackfillPayload{
		PerGroupTopK: perGroupTopK,
		Keys:         keys,
	})
	if err != nil {
		return nil, err
	}
	params[common.StrictGroupBackfillKey] = backfillJSON
	encodedParams, err := json.Marshal(params)
	if err != nil {
		return nil, err
	}
	qi.SearchParams = string(encodedParams)
	qi.Topk = int64(len(keys))
	qi.GroupSize = perGroupTopK
	qi.StrictGroupSize = true
	return proto.Marshal(&planNode)
}

func (t *SearchTask) executeStrictGroupBackfill(
	ctx context.Context,
	workload shardclient.CollectionWorkLoad,
	round2Plan []byte,
	round2TopK int64,
	channelsMvcc map[string]uint64,
) ([]*internalpb.SearchResults, error) {
	var mu sync.Mutex
	resultsByChannel := make(map[string]*internalpb.SearchResults)
	channelOrder := make([]string, 0, len(channelsMvcc))

	round2Workload := workload
	round2Workload.Hedgeable = false
	round2Workload.OverloadRetryable = true
	round2Workload.Exec = func(execCtx context.Context, nodeID int64, qn types.QueryNodeClient, channel string) error {
		req := t.shardSearchRequest(nodeID, channel)
		req.EnableExprCache = true
		req.Req.SerializedExprPlan = round2Plan
		req.Req.Topk = round2TopK
		req.Req.GroupSize = t.GetGroupSize()
		req.Req.Offset = 0
		if ts, ok := channelsMvcc[channel]; ok && ts > 0 {
			req.Req.MvccTimestamp = ts
		}
		resp, err := qn.Search(execCtx, req)
		if err != nil {
			if execCtx.Err() == nil && t.shardClientMgr != nil {
				t.shardClientMgr.InvalidateShardLeaderCache([]int64{t.GetCollectionID()})
			}
			return err
		}
		if !merr.Ok(resp.GetStatus()) {
			err = merr.Error(resp.GetStatus())
			if (resp.GetStatus().GetErrorCode() == commonpb.ErrorCode_NotShardLeader || errors.Is(err, merr.ErrCollectionNotLoaded)) &&
				t.shardClientMgr != nil {
				t.shardClientMgr.InvalidateShardLeaderCache([]int64{t.GetCollectionID()})
			}
			return err
		}
		if t.lb != nil {
			t.lb.UpdateCostMetrics(nodeID, resp.GetCostAggregation())
		}
		mu.Lock()
		if _, exists := resultsByChannel[channel]; !exists {
			channelOrder = append(channelOrder, channel)
		}
		resultsByChannel[channel] = resp
		mu.Unlock()
		return nil
	}

	if err := t.executeSearch(ctx, round2Workload); err != nil {
		return nil, err
	}
	sort.Strings(channelOrder)
	out := make([]*internalpb.SearchResults, 0, len(channelOrder))
	for _, ch := range channelOrder {
		out = append(out, resultsByChannel[ch])
	}
	return out, nil
}

// mergeTwoRoundStrictGroupResults combines Round 1's locked global groups with
// Round 2's backfill hits. Offset prefix groups (ordinal < offset) retain their
// Round 1 prefix ordering so downstream searchReduceOperator always skips the
// exact groups excluded from Round 2; remaining locked groups are merged in
// (score DESC, pk ASC) order, deduplicated by PK, and capped at groupSize per
// group.
func mergeTwoRoundStrictGroupResults(
	round1Result *internalpb.SearchResults,
	round2Results []*internalpb.SearchResults,
	gbFieldID int64,
	topK int64,
	offset int64,
	groupSize int64,
	pkType schemapb.DataType,
	lockedIndex map[any]int,
) (*internalpb.SearchResults, error) {
	round1Data, err := decodeSearchResultPayload(round1Result)
	if err != nil {
		return nil, err
	}
	if round1Data == nil || len(round1Data.GetScores()) == 0 {
		return round1Result, nil
	}

	out := &internalpb.SearchResults{
		Status:             merr.Success(),
		MetricType:         round1Result.GetMetricType(),
		NumQueries:         1,
		TopK:               topK,
		IsTopkReduce:       round1Result.GetIsTopkReduce(),
		IsRecallEvaluation: round1Result.GetIsRecallEvaluation(),
		ChannelsMvcc:       round1Result.GetChannelsMvcc(),
		CostAggregation:    round1Result.GetCostAggregation(),
		ScannedRemoteBytes: round1Result.GetScannedRemoteBytes(),
		ScannedTotalBytes:  round1Result.GetScannedTotalBytes(),
	}

	type decodedSource struct {
		data        *schemapb.SearchResultData
		idxComp     *typeutil.FieldDataIdxComputer
		gbIter      func(int) any
		gbField     *schemapb.FieldData
		hasNullable bool
	}
	sources := make([]decodedSource, 0, 1+len(round2Results))
	addSource := func(data *schemapb.SearchResultData) error {
		if data == nil || len(data.GetScores()) == 0 {
			return nil
		}
		gbField := reduce.FindGroupByFieldData(data, gbFieldID, true)
		if gbField == nil {
			return merr.WrapErrParameterInvalidMsg("group-by field %d missing from strict group merge source", gbFieldID)
		}
		sources = append(sources, decodedSource{
			data:        data,
			idxComp:     typeutil.NewFieldDataIdxComputer(data.GetFieldsData()),
			gbIter:      typeutil.GetDataIterator(gbField),
			gbField:     gbField,
			hasNullable: len(typeutil.GetFieldDataValidData(gbField)) > 0,
		})
		return nil
	}
	if err := addSource(round1Data); err != nil {
		return nil, err
	}
	for _, r2 := range round2Results {
		if r2 == nil {
			continue
		}
		out.ScannedRemoteBytes += r2.GetScannedRemoteBytes()
		out.ScannedTotalBytes += r2.GetScannedTotalBytes()
		data, err := decodeSearchResultPayload(r2)
		if err != nil {
			return nil, err
		}
		if err := addSource(data); err != nil {
			return nil, err
		}
	}

	type hitRef struct {
		srcIdx   int
		row      int64
		score    float32
		pk       any
		groupKey any
		rawGroup any
	}
	offsetInt := int(max(int64(0), offset))
	prefixHits := make([]hitRef, 0)
	bodyCandidates := make([]hitRef, 0)
	seenPrefixPK := make(map[any]struct{})

	for srcIdx, src := range sources {
		scores := src.data.GetScores()
		ids := src.data.GetIds()
		for row := range scores {
			rawGroup := src.gbIter(row)
			groupKey := reduce.NormalizeScalar(rawGroup)
			ord, ok := lockedIndex[groupKey]
			if !ok {
				continue
			}
			pk := typeutil.GetPK(ids, int64(row))
			ref := hitRef{
				srcIdx:   srcIdx,
				row:      int64(row),
				score:    scores[row],
				pk:       pk,
				groupKey: groupKey,
				rawGroup: rawGroup,
			}
			if ord < offsetInt {
				if srcIdx == 0 {
					if _, dup := seenPrefixPK[pk]; !dup {
						seenPrefixPK[pk] = struct{}{}
						prefixHits = append(prefixHits, ref)
					}
				}
				continue
			}
			bodyCandidates = append(bodyCandidates, ref)
		}
	}

	sort.SliceStable(bodyCandidates, func(i, j int) bool {
		a, b := bodyCandidates[i], bodyCandidates[j]
		if a.score != b.score {
			return a.score > b.score
		}
		if typeutil.ComparePK(a.pk, b.pk) {
			return true
		}
		if typeutil.ComparePK(b.pk, a.pk) {
			return false
		}
		return a.srcIdx < b.srcIdx
	})

	seenPK := make(map[any]struct{}, len(seenPrefixPK)+len(bodyCandidates))
	for pk := range seenPrefixPK {
		seenPK[pk] = struct{}{}
	}
	groupCounts := make(map[any]int64, len(lockedIndex))
	selected := make([]hitRef, 0, len(prefixHits)+len(bodyCandidates))
	selected = append(selected, prefixHits...)
	for _, cand := range bodyCandidates {
		if _, dup := seenPK[cand.pk]; dup {
			continue
		}
		if groupCounts[cand.groupKey] >= groupSize {
			continue
		}
		seenPK[cand.pk] = struct{}{}
		groupCounts[cand.groupKey]++
		selected = append(selected, cand)
	}

	totalHits := len(selected)
	ids := &schemapb.IDs{}
	switch pkType {
	case schemapb.DataType_Int64:
		ids.IdField = &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: make([]int64, 0, totalHits)}}
	case schemapb.DataType_VarChar:
		ids.IdField = &schemapb.IDs_StrId{StrId: &schemapb.StringArray{Data: make([]string, 0, totalHits)}}
	}
	mergedData := &schemapb.SearchResultData{
		NumQueries:       1,
		TopK:             topK,
		Topks:            []int64{int64(totalHits)},
		Ids:              ids,
		Scores:           make([]float32, 0, totalHits),
		PrimaryFieldName: round1Data.GetPrimaryFieldName(),
		AllSearchCount:   round1Data.GetAllSearchCount(),
	}
	if len(round1Data.GetFieldsData()) > 0 {
		mergedData.FieldsData = typeutil.PrepareResultFieldData(round1Data.GetFieldsData(), int64(totalHits))
	}

	gbMeta := sources[0].gbField
	gbBuilder, err := typeutil.NewFieldDataBuilder(gbMeta.GetType(), true, totalHits)
	if err != nil {
		return nil, err
	}
	anyNullable := false
	for _, src := range sources {
		if src.hasNullable {
			anyNullable = true
			break
		}
	}

	for _, hit := range selected {
		src := sources[hit.srcIdx]
		typeutil.AppendPKs(mergedData.Ids, hit.pk)
		mergedData.Scores = append(mergedData.Scores, hit.score)
		if len(mergedData.FieldsData) > 0 && len(src.data.GetFieldsData()) > 0 {
			fieldIdxs := src.idxComp.Compute(hit.row)
			typeutil.AppendFieldData(mergedData.FieldsData, src.data.GetFieldsData(), hit.row, fieldIdxs...)
		}
		gbBuilder.Add(hit.rawGroup)
	}

	gbField := gbBuilder.Build()
	gbField.FieldId = gbMeta.GetFieldId()
	gbField.FieldName = gbMeta.GetFieldName()
	if anyNullable && len(typeutil.GetFieldDataValidData(gbField)) == 0 && totalHits > 0 {
		typeutil.SetFieldDataValidData(gbField, slices.Repeat([]bool{true}, totalHits))
	}
	mergedData.GroupByFieldValues = []*schemapb.FieldData{gbField}
	out.ResultData = mergedData
	return out, nil
}
