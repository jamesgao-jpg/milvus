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
	"encoding/json"
	"io"
	"sync"
	"sync/atomic"

	"github.com/cockroachdb/errors"
	"golang.org/x/sync/errgroup"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/querynodev2/segments"
	"github.com/milvus-io/milvus/internal/util/reduce"
	searchreducestream "github.com/milvus-io/milvus/internal/util/searchutil/reduce_stream"
	"github.com/milvus-io/milvus/internal/util/segcore"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/timerecord"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

type groupBySegmentIteratorOpener interface {
	OpenGroupBySegmentIterator(ctx context.Context, req *segcore.SearchRequest, fullTopK int64, batchSize int64) (*segcore.SearchSegmentIterator, func(), error)
}

type groupBySegmentIteratorStream struct {
	*reduce.SegmentIterator[*internalpb.SearchResults]
	minQueryIdx *atomic.Int64
}

func (s *groupBySegmentIteratorStream) SkipToQuery(queryIndex int64) {
	for {
		cur := s.minQueryIdx.Load()
		if queryIndex <= cur {
			return
		}
		if s.minQueryIdx.CompareAndSwap(cur, queryIndex) {
			return
		}
	}
}

type managedGroupByReduceStream struct {
	inner                 *searchreducestream.OrderedReduceStream
	tr                    *timerecord.TimeRecorder
	channelsMvcc          map[string]uint64
	isTopkReduce          bool
	isRecallEvaluation    bool
	firstChunkSent        bool
	strictPhase1Supported bool
	strictPhase1Truncated *atomic.Bool
	emittedChunks         atomic.Int64
	releaseOnce           sync.Once
	releaseFn             func()
}

func (s *managedGroupByReduceStream) StrictGroupPhase1Supported() bool {
	return s.strictPhase1Supported
}

func (s *managedGroupByReduceStream) StrictGroupPhase1Truncated() bool {
	return s.strictPhase1Truncated != nil && s.strictPhase1Truncated.Load()
}

func (s *managedGroupByReduceStream) Recv() (*internalpb.SearchResults, error) {
	chunk, err := s.inner.Recv()
	if err != nil {
		return nil, err
	}
	s.emittedChunks.Add(1)
	if !s.firstChunkSent {
		s.firstChunkSent = true
		if len(s.channelsMvcc) > 0 {
			chunk.ChannelsMvcc = s.channelsMvcc
		}
		if s.isTopkReduce {
			chunk.IsTopkReduce = true
		}
		chunk.IsRecallEvaluation = s.isRecallEvaluation
		if chunk.CostAggregation == nil {
			chunk.CostAggregation = &internalpb.CostAggregation{}
		}
		chunk.CostAggregation.ResponseTime = s.tr.ElapseSpan().Milliseconds()
	}
	return chunk, nil
}

func (s *managedGroupByReduceStream) Close() error {
	closeErr := s.inner.Close()
	s.releaseOnce.Do(func() {
		if s.releaseFn != nil {
			s.releaseFn()
		}
	})
	return closeErr
}

func (s *managedGroupByReduceStream) Interrupt() (*internalpb.SearchResults, error) {
	return s.inner.Interrupt()
}

func isSupportedStrictGroupFieldType(dt schemapb.DataType) bool {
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

func singleGroupByFieldID(qi *planpb.QueryInfo) (int64, bool) {
	if qi == nil {
		return 0, false
	}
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

// injectStrictGroupPhase1Only locally clones req and injects
// "strict_group_phase1_only": true into QueryInfo.search_params when this
// QueryNode is configured for per_group strict grouping and the request shape
// is eligible for Phase 3 Round 1.
func injectStrictGroupPhase1Only(req *querypb.SearchRequest, schema *schemapb.CollectionSchema) (*querypb.SearchRequest, bool, error) {
	if paramtable.Get().QueryNodeCfg.StrictGroupStrategy.GetValue() != "per_group" {
		return req, false, nil
	}
	if req == nil || req.GetFilterOnly() {
		return req, false, nil
	}
	ireq := req.GetReq()
	if ireq == nil || ireq.GetIsAdvanced() || len(ireq.GetSubReqs()) > 0 {
		return req, false, nil
	}
	if ireq.GetNq() != 1 || ireq.GetTopk() <= 0 || ireq.GetIsIterator() || ireq.GetIsRecallEvaluation() {
		return req, false, nil
	}
	if len(ireq.GetSerializedExprPlan()) == 0 {
		return req, false, nil
	}
	var planNode planpb.PlanNode
	if err := proto.Unmarshal(ireq.GetSerializedExprPlan(), &planNode); err != nil {
		return req, false, nil
	}
	if len(planNode.GetScorers()) > 0 || len(planNode.GetQuerynodeFunctionChains()) > 0 {
		return req, false, nil
	}
	vecAnns := planNode.GetVectorAnns()
	if vecAnns == nil || vecAnns.GetQueryInfo() == nil {
		return req, false, nil
	}
	qi := vecAnns.GetQueryInfo()
	if !qi.GetStrictGroupSize() || qi.GetGroupSize() <= 1 || qi.GetTopk() <= 0 {
		return req, false, nil
	}
	if qi.GetSearchTopkRatio() != 0 || qi.GetRefineTopkRatio() != 0 || qi.GetSearchIteratorV2Info() != nil {
		return req, false, nil
	}
	gbFieldID, ok := singleGroupByFieldID(qi)
	if !ok {
		return req, false, nil
	}
	if schema != nil {
		vecField := typeutil.GetField(schema, vecAnns.GetFieldId())
		if vecField != nil && vecField.GetDataType() == schemapb.DataType_ArrayOfVector {
			return req, false, nil
		}
		gbField := typeutil.GetField(schema, gbFieldID)
		if gbField == nil || !isSupportedStrictGroupFieldType(gbField.GetDataType()) {
			return req, false, nil
		}
	}

	rawParams := qi.GetSearchParams()
	if rawParams == "" {
		rawParams = "{}"
	}
	var params map[string]json.RawMessage
	if err := json.Unmarshal([]byte(rawParams), &params); err != nil {
		return req, false, merr.WrapErrParameterInvalidMsg("invalid search params: %s", err)
	}
	if params == nil {
		params = make(map[string]json.RawMessage)
	}
	if _, hasBackfill := params[common.StrictGroupBackfillKey]; hasBackfill {
		return req, false, nil
	}
	params[common.StrictGroupPhase1OnlyKey] = json.RawMessage("true")
	if _, hasStrategy := params[common.StrictGroupStrategyKey]; !hasStrategy {
		params[common.StrictGroupStrategyKey] = json.RawMessage(`"per_group"`)
	}
	encoded, err := json.Marshal(params)
	if err != nil {
		return req, false, err
	}
	qi.SearchParams = string(encoded)
	updatedPlan, err := proto.Marshal(&planNode)
	if err != nil {
		return req, false, err
	}
	clonedIReq := *ireq
	clonedIReq.SerializedExprPlan = updatedPlan
	clonedReq := *req
	clonedReq.Req = &clonedIReq
	return &clonedReq, true, nil
}

func queryInfoHasBoolParam(qi *planpb.QueryInfo, key string) bool {
	if qi == nil || qi.GetSearchParams() == "" {
		return false
	}
	var params map[string]json.RawMessage
	if err := json.Unmarshal([]byte(qi.GetSearchParams()), &params); err != nil {
		return false
	}
	raw, ok := params[key]
	if !ok {
		return false
	}
	var v bool
	return json.Unmarshal(raw, &v) == nil && v
}

func queryInfoHasParam(qi *planpb.QueryInfo, key string) bool {
	if qi == nil || qi.GetSearchParams() == "" {
		return false
	}
	var params map[string]json.RawMessage
	if err := json.Unmarshal([]byte(qi.GetSearchParams()), &params); err != nil {
		return false
	}
	_, ok := params[key]
	return ok
}

// isEligibleGroupBySegmentIteratorRequest checks whether a Worker QN
// SearchSegmentsStream request can run through lazy per-segment
// GroupBySegmentIterators merged by a worker-level OrderedReduceStream.
func isEligibleGroupBySegmentIteratorRequest(req *querypb.SearchRequest) bool {
	if req == nil || req.GetScope() != querypb.DataScope_Historical || req.GetFilterOnly() {
		return false
	}
	ireq := req.GetReq()
	if ireq == nil || ireq.GetIsAdvanced() || len(ireq.GetSubReqs()) > 0 {
		return false
	}
	if ireq.GetNq() <= 0 || ireq.GetTopk() <= 0 || len(ireq.GetPlaceholderGroup()) == 0 {
		return false
	}
	if ireq.GetGroupByFieldId() <= 0 && len(ireq.GetGroupByFieldIds()) == 0 {
		return false
	}
	if ireq.GetIsIterator() || ireq.GetIsRecallEvaluation() {
		return false
	}
	if len(ireq.GetSerializedExprPlan()) == 0 {
		return false
	}
	var planNode planpb.PlanNode
	if err := proto.Unmarshal(ireq.GetSerializedExprPlan(), &planNode); err != nil {
		return false
	}
	if len(planNode.GetScorers()) > 0 || len(planNode.GetQuerynodeFunctionChains()) > 0 {
		return false
	}
	vecAnns := planNode.GetVectorAnns()
	if vecAnns == nil || vecAnns.GetQueryInfo() == nil {
		return false
	}
	qi := vecAnns.GetQueryInfo()
	if qi.GetTopk() <= 0 {
		return false
	}
	if queryInfoHasParam(qi, common.StrictGroupBackfillKey) {
		return false
	}
	if qi.GetStrictGroupSize() && max(int64(1), qi.GetGroupSize()) > 1 {
		if !queryInfoHasBoolParam(qi, common.StrictGroupPhase1OnlyKey) {
			return false
		}
		if ireq.GetNq() != 1 {
			return false
		}
		if _, ok := singleGroupByFieldID(qi); !ok {
			return false
		}
	}
	if qi.GetSearchTopkRatio() != 0 || qi.GetRefineTopkRatio() != 0 || qi.GetSearchIteratorV2Info() != nil {
		return false
	}
	if qi.GetGroupByFieldId() <= 0 && len(qi.GetGroupByFieldIds()) == 0 {
		return false
	}
	return true
}

func resolveGroupBySegmentIteratorBatchSize(fullTopK int64, groupSize int64, cfgBatchSize int64) int64 {
	if cfgBatchSize <= 0 || fullTopK <= 0 {
		return 0
	}
	maxHits := fullTopK
	if groupSize > 1 {
		if maxHits > (1<<62)/groupSize {
			maxHits = 1 << 62
		} else {
			maxHits *= groupSize
		}
	}
	if cfgBatchSize > maxHits {
		return maxHits
	}
	return cfgBatchSize
}

// openGroupBySearchSegmentsStream opens one native GroupBySegmentIterator per
// pinned sealed segment and merges them lazily with a worker-level
// OrderedReduceStream. Returns (nil, false, nil) when disabled or ineligible so
// callers fall back cleanly to Batch SearchSegments.
func (node *QueryNode) openGroupBySearchSegmentsStream(
	ctx context.Context,
	req *querypb.SearchRequest,
	chunkBytes int32,
) (searchreducestream.ReduceStream, bool, error) {
	cfgBatchSize := paramtable.Get().QueryNodeCfg.GroupBySegmentIteratorBatchSize.GetAsInt64()
	if cfgBatchSize <= 0 || chunkBytes <= 0 || node == nil || node.manager == nil || node.lifetime == nil {
		return nil, false, nil
	}
	strictPhase1Requested := searchreducestream.StrictGroupPhase1OnlyEnabled(ctx)
	strictPhase1Active := false
	if strictPhase1Requested {
		var collSchema *schemapb.CollectionSchema
		if coll := node.manager.Collection.Get(req.GetReq().GetCollectionID()); coll != nil {
			collSchema = coll.Schema()
		}
		var injErr error
		req, strictPhase1Active, injErr = injectStrictGroupPhase1Only(req, collSchema)
		if injErr != nil {
			return nil, false, injErr
		}
	}
	if !isEligibleGroupBySegmentIteratorRequest(req) {
		return nil, false, nil
	}

	if err := node.lifetime.Add(merr.IsHealthy); err != nil {
		return nil, false, err
	}
	lifeDone := false
	releaseLifetime := func() {
		if !lifeDone {
			lifeDone = true
			node.lifetime.Done()
		}
	}

	collID := req.GetReq().GetCollectionID()
	if !node.manager.Collection.Ref(collID, 1) {
		releaseLifetime()
		return nil, false, merr.WrapErrCollectionNotLoaded(collID)
	}
	collection := node.manager.Collection.Get(collID)
	collUnrefed := false
	releaseCollection := func() {
		if !collUnrefed {
			collUnrefed = true
			node.manager.Collection.Unref(collID, 1)
		}
	}
	cleanupScope := func() {
		releaseCollection()
		releaseLifetime()
	}

	pkField, err := typeutil.GetPrimaryFieldSchema(collection.Schema())
	if err != nil {
		cleanupScope()
		return nil, false, err
	}

	pinned, err := segments.PinHistoricalSegments(ctx, node.manager, collID, req.GetReq().GetPartitionIDs(), req.GetSegmentIDs())
	if err != nil {
		cleanupScope()
		return nil, false, err
	}
	if len(pinned) == 0 {
		cleanupScope()
		return nil, false, nil
	}

	openers := make([]groupBySegmentIteratorOpener, len(pinned))
	for i, seg := range pinned {
		opener, ok := seg.(groupBySegmentIteratorOpener)
		if !ok {
			node.manager.Segment.Unpin(pinned)
			cleanupScope()
			return nil, false, nil
		}
		openers[i] = opener
	}

	tr := timerecord.NewTimeRecorder("groupBySearchSegmentsStream")
	searchReq, err := collection.NewSearchRequest(req, req.GetReq().GetPlaceholderGroup())
	if err != nil {
		node.manager.Segment.Unpin(pinned)
		cleanupScope()
		return nil, false, err
	}
	defer searchReq.Delete()

	ireq := req.GetReq()
	fullTopK := ireq.GetTopk()
	groupSize := max(int64(1), ireq.GetGroupSize())
	batchSize := resolveGroupBySegmentIteratorBatchSize(fullTopK, groupSize, cfgBatchSize)
	if batchSize <= 0 {
		node.manager.Segment.Unpin(pinned)
		cleanupScope()
		return nil, false, nil
	}
	metricType := searchReq.Plan().GetMetricType()

	type openedLeaf struct {
		iter  *segcore.SearchSegmentIterator
		unpin func()
	}
	opened := make([]openedLeaf, len(pinned))
	closeOpened := func() {
		for _, leaf := range opened {
			if leaf.iter != nil {
				_ = leaf.iter.Close()
			}
			if leaf.unpin != nil {
				leaf.unpin()
			}
		}
	}

	openOne := func(openCtx context.Context, idx int) error {
		it, unpin, openErr := openers[idx].OpenGroupBySegmentIterator(openCtx, searchReq, fullTopK, batchSize)
		if openErr != nil {
			return openErr
		}
		opened[idx] = openedLeaf{iter: it, unpin: unpin}
		return nil
	}

	if len(pinned) == 1 {
		err = openOne(ctx, 0)
	} else {
		group, groupCtx := errgroup.WithContext(ctx)
		for i := range pinned {
			idx := i
			group.Go(func() error {
				return openOne(groupCtx, idx)
			})
		}
		err = group.Wait()
	}
	if err != nil {
		closeOpened()
		node.manager.Segment.Unpin(pinned)
		cleanupScope()
		if errors.Is(err, merr.ErrSegcoreUnsupported) {
			return nil, false, nil
		}
		return nil, false, err
	}

	children := make([]searchreducestream.ReduceStream, len(pinned))
	var anyPhase1Truncated atomic.Bool
	var pullCalls, pulledCandidates, eofSegments atomic.Int64
	reqID := ireq.GetBase().GetMsgID()
	nq := ireq.GetNq()
	serverID := node.GetNodeID()
	segMgr := node.manager.Segment
	for i := range pinned {
		leaf := opened[i]
		seg := pinned[i]
		relatedDataSize := segments.GetSegmentRelatedDataSize(seg)
		minQueryIdx := &atomic.Int64{}

		children[i] = &groupBySegmentIteratorStream{
			SegmentIterator: reduce.NewSegmentIterator(
				ctx,
				func(pullCtx context.Context) (*internalpb.SearchResults, error) {
					pullCalls.Add(1)
					chunk, nextErr := leaf.iter.Next(pullCtx, minQueryIdx.Load())
					if leaf.iter.Phase1Truncated() {
						anyPhase1Truncated.Store(true)
					}
					if nextErr != nil {
						if errors.Is(nextErr, io.EOF) {
							eofSegments.Add(1)
							return nil, io.EOF
						}
						return nil, nextErr
					}
					pulledCandidates.Add(chunk.PulledCount)
					res := &internalpb.SearchResults{
						Status:             merr.Success(),
						Base:               &commonpb.MsgBase{SourceID: serverID},
						ReqID:              reqID,
						MetricType:         metricType,
						NumQueries:         nq,
						TopK:               fullTopK,
						ResultData:         chunk.ResultData,
						ScannedRemoteBytes: chunk.ScannedRemoteBytes,
						ScannedTotalBytes:  chunk.ScannedTotalBytes,
					}
					if chunk.IsFirstChunk {
						res.CostAggregation = &internalpb.CostAggregation{
							TotalRelatedDataSize: relatedDataSize,
						}
					}
					return res, nil
				},
				func() error {
					closeErr := leaf.iter.Close()
					if leaf.unpin != nil {
						leaf.unpin()
					}
					return closeErr
				},
				func() {
					segMgr.Unpin([]segments.Segment{seg})
				},
			),
			minQueryIdx: minQueryIdx,
		}
	}

	reduceReq := &internalpb.SearchRequest{
		Nq:              nq,
		Topk:            fullTopK,
		MetricType:      metricType,
		GroupByFieldId:  ireq.GetGroupByFieldId(),
		GroupByFieldIds: ireq.GetGroupByFieldIds(),
		GroupSize:       groupSize,
	}
	maxOutput := paramtable.Get().QuotaConfig.MaxOutputSize.GetAsInt64()
	reducer := searchreducestream.NewShardReduceStream(reduceReq, children, pkField.GetDataType(), maxOutput, int(chunkBytes))
	if strictPhase1Active {
		reducer.WithStopOnGroupCount()
	}
	channelsMvcc := make(map[string]uint64, len(req.GetDmlChannels()))
	for _, ch := range req.GetDmlChannels() {
		channelsMvcc[ch] = ireq.GetMvccTimestamp()
	}
	managed := &managedGroupByReduceStream{
		inner:                 reducer,
		tr:                    tr,
		channelsMvcc:          channelsMvcc,
		isTopkReduce:          ireq.GetIsTopkReduce(),
		isRecallEvaluation:    ireq.GetIsRecallEvaluation(),
		strictPhase1Supported: strictPhase1Active,
		strictPhase1Truncated: &anyPhase1Truncated,
	}
	managed.releaseFn = func() {
		mlog.Debug(ctx, "groupBy segment iterator stream done",
			mlog.Int64("collectionID", collID),
			mlog.Int64("msgID", reqID),
			mlog.Int("segments", len(pinned)),
			mlog.Int64("batchSize", batchSize),
			mlog.Int64("pullCalls", pullCalls.Load()),
			mlog.Int64("pulledCandidates", pulledCandidates.Load()),
			mlog.Int64("eofSegments", eofSegments.Load()),
			mlog.Int64("emittedChunks", managed.emittedChunks.Load()),
			mlog.Bool("strictPhase1", strictPhase1Active),
			mlog.Bool("phase1Truncated", anyPhase1Truncated.Load()),
			mlog.Int64("elapsedMs", tr.ElapseSpan().Milliseconds()),
		)
		cleanupScope()
	}
	return managed, true, nil
}
