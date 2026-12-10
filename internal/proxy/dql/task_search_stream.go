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
	"io"
	"math"
	"sort"
	"sync"
	"sync/atomic"

	"github.com/cockroachdb/errors"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/proxy/shardclient"
	"github.com/milvus-io/milvus/internal/types"
	searchreducestream "github.com/milvus-io/milvus/internal/util/searchutil/reduce_stream"
	"github.com/milvus-io/milvus/pkg/v3/mlog"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/retry"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func (t *SearchTask) supportsStreamingReduce() bool {
	if paramtable.Get().QueryNodeCfg.PartialResultRequiredDataRatio.GetAsFloat() < 1 {
		return false
	}
	if t.SearchRequest == nil {
		return false
	}
	// Request validation and the selected fusion/rerank pipeline are the
	// same as Batch. The stream only changes how candidates reach them.
	return true
}

func (t *SearchTask) executeSearchStream(ctx context.Context, workload shardclient.CollectionWorkLoad, chunkBytes int64) error {
	pk, err := t.schema.GetPkField()
	if err != nil {
		return err
	}
	pullCredits := paramtable.Get().ProxyCfg.EnableReduceStreamPullCredits.GetAsBool() && !t.GetIsAdvanced()
	twoRoundStrictGroup := t.canUseTwoRoundStrictGroup()
	invalidate := func() {
		if t.shardClientMgr != nil {
			t.shardClientMgr.InvalidateShardLeaderCache([]int64{t.GetCollectionID()})
		}
	}
	err = runReduceStreamWithRetry(ctx, invalidate, func() (bool, error) {
		if twoRoundStrictGroup {
			return t.executeTwoRoundStrictGroupAttempt(ctx, workload, pk.GetDataType(), chunkBytes, pullCredits)
		}
		return t.executeSearchStreamAttempt(ctx, workload, pk.GetDataType(), chunkBytes, pullCredits)
	})
	if twoRoundStrictGroup && errors.Is(err, errFallbackTwoRoundStrictGroup) {
		// A segment could not serve Round 2 backfill (e.g., missing raw scalar
		// column for BuildGroupOffsets). Fall back cleanly to standard Batch.
		workload.Hedgeable = true
		return t.executeSearch(ctx, workload)
	}
	return err
}

func (t *SearchTask) executeSearchStreamAttempt(ctx context.Context, workload shardclient.CollectionWorkLoad, pkType schemapb.DataType, chunkBytes int64, pullCredits bool) (bool, error) {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)

	var mu sync.Mutex
	var streams []searchreducestream.ReduceStream
	workload.CancelOnFailure = cancel
	// Serial overload failover only; openSearchStream does not publish via CommitAttempt.
	workload.OverloadRetryable = true
	workload.Exec = func(ctx context.Context, nodeID int64, qn types.QueryNodeClient, channel string) error {
		if pullCredits {
			ctx = searchreducestream.WithPullCredits(ctx)
		}
		stream, err := t.openSearchStream(ctx, qn, nodeID, channel, int32(min(chunkBytes, math.MaxInt32)))
		if err != nil {
			return err
		}
		mu.Lock()
		streams = append(streams, stream)
		mu.Unlock()
		return nil
	}
	if err := t.executeSearch(ctx, workload); err != nil {
		if cause := context.Cause(ctx); cause != nil && !errors.Is(cause, ctx.Err()) {
			err = cause
		}
		for _, stream := range streams {
			_ = stream.Close()
		}
		return false, err
	}

	maxOutput := paramtable.Get().QuotaConfig.MaxOutputSize.GetAsInt64()
	if searchreducestream.CanStreamHybrid(t.SearchRequest) {
		result, err := searchreducestream.ReduceHybridSearchStreams(ctx, t.SearchRequest, streams, func(index int, inputs []searchreducestream.ReduceStream) (*internalpb.SubSearchResults, error) {
			sub := t.GetSubReqs()[index]
			req := &internalpb.SearchRequest{
				Nq: sub.GetNq(), Topk: sub.GetTopk(), Offset: sub.GetOffset(), MetricType: sub.GetMetricType(),
				GroupByFieldId: sub.GetGroupByFieldId(), GroupByFieldIds: t.GetGroupByFieldIds(), GroupSize: sub.GetGroupSize(),
			}
			newReducer := searchreducestream.NewReduceStream
			if req.GetGroupByFieldId() > 0 || len(req.GetGroupByFieldIds()) > 0 {
				newReducer = searchreducestream.NewHybridGroupReduceStream
			}
			chunk, err := consumeSearchResultStream(ctx, newReducer(req, inputs, pkType, maxOutput, int(chunkBytes)))
			if err != nil {
				return nil, err
			}
			// Keep raw scores and the prefix before OFFSET. The existing
			// Hybrid pipeline applies pagination and fusion once, after all indexes finish.
			return &internalpb.SubSearchResults{
				ReqIndex: int64(index), NumQueries: req.Nq, TopK: req.Topk,
				MetricType: chunk.GetMetricType(), ResultData: chunk.GetResultData(),
			}, nil
		})
		if err == nil {
			t.resultBuf.Insert(result)
		}
		return true, err
	}
	if t.GetIsAdvanced() {
		results, err := searchreducestream.DrainSearchStreams(ctx, streams)
		if err != nil {
			return true, err
		}
		for _, result := range results {
			t.resultBuf.Insert(result)
		}
		return true, nil
	}
	result, err := consumeSearchResultStream(ctx, searchreducestream.NewReduceStream(t.SearchRequest, streams, pkType, maxOutput, int(chunkBytes)))
	if pullCredits || t.GetGroupByFieldId() > 0 || len(t.GetGroupByFieldIds()) > 0 {
		mlog.Debug(ctx, "proxy search stream finished",
			mlog.Int64("collectionID", t.GetCollectionID()),
			mlog.Int64("topK", t.GetTopk()),
			mlog.Int64("groupSize", t.GetGroupSize()),
			mlog.Bool("pullCredits", pullCredits),
			mlog.Int("shards", len(streams)),
			mlog.Int64("remoteChunksConsumed", countConsumedRemoteChunks(streams)),
			mlog.Err(err),
		)
	}
	if err == nil && t.resultBuf != nil {
		// The pipeline receives the bounded candidates in merge order. For
		// grouped Search it applies the group offset, output order and aggregation.
		t.resultBuf.Insert(result)
	}
	return true, err
}

// runReduceStreamWithRetry retries a streaming execution only after all
// vchannel streams open and a subsequent receive fails with a retryable error.
func runReduceStreamWithRetry(ctx context.Context, invalidate func(), attempt func() (opened bool, err error)) error {
	maxAttempts := max(1, 1+paramtable.Get().ProxyCfg.RetryTimesOnReplica.GetAsInt())
	var lastErr error
	for range maxAttempts {
		opened, err := attempt()
		if err == nil {
			return nil
		}
		if !opened || !isStreamRetryableErr(ctx, err) {
			return err
		}
		if invalidate != nil {
			invalidate()
		}
		lastErr = err
	}
	return lastErr
}

func isStreamRetryableErr(ctx context.Context, err error) bool {
	if err == nil || ctx.Err() != nil || errors.Is(err, merr.ErrServiceTooManyRequests) {
		return false
	}
	if merr.IsRetryableErr(err) {
		return true
	}
	for e := err; e != nil; e = errors.Unwrap(e) {
		if status.Code(e) == codes.Unavailable {
			return true
		}
	}
	return false
}

func consumeSearchResultStream(ctx context.Context, reducer *searchreducestream.OrderedReduceStream) (result *internalpb.SearchResults, err error) {
	for {
		chunk, recvErr := reducer.Recv()
		if errors.Is(recvErr, io.EOF) {
			break
		}
		if recvErr != nil {
			err = recvErr
			break
		}
		if result == nil {
			result = chunk
		} else {
			result.ResultData = searchreducestream.AppendSearchData(result.GetResultData(), chunk.GetResultData())
		}
		counts := result.GetResultData().GetTopks()
		if len(counts) > 0 && reducer.WindowFull(counts[len(counts)-1]) {
			break
		}
	}
	closeErr := reducer.Close()
	if err != nil {
		if closeErr != nil {
			mlog.Warn(ctx, "failed to close Search ReduceStream", mlog.Err(closeErr))
		}
		return nil, err
	}
	if closeErr != nil {
		return nil, closeErr
	}
	if result != nil && !reducer.PreservesCandidates() {
		sorted, sortErr := sortSearchResultDataIfNeeded(result.GetResultData())
		if sortErr != nil {
			return nil, sortErr
		}
		result.ResultData = sorted
	}
	return result, nil
}

// sortSearchResultDataIfNeeded restores per-query (score DESC, pk ASC,
// elementIndex ASC) order when an upstream non-monotonic AnnIterator emits a
// higher-scoring hit in a later pull. In the already-sorted case it performs
// one O(K) pass and returns data unchanged with zero allocations.
func sortSearchResultDataIfNeeded(data *schemapb.SearchResultData) (*schemapb.SearchResultData, error) {
	scores := data.GetScores()
	total := int64(len(scores))
	if total <= 1 || int64(typeutil.GetSizeOfIDs(data.GetIds())) != total {
		return data, nil
	}

	elems := data.GetElementIndices().GetData()
	rowLess := func(a, b int64) bool {
		if scores[a] != scores[b] {
			return scores[a] > scores[b]
		}
		pkA := typeutil.GetPK(data.GetIds(), a)
		pkB := typeutil.GetPK(data.GetIds(), b)
		if typeutil.ComparePK(pkA, pkB) {
			return true
		}
		if typeutil.ComparePK(pkB, pkA) {
			return false
		}
		if int(a) < len(elems) && int(b) < len(elems) {
			return elems[a] < elems[b]
		}
		return false
	}

	needsSort := false
	var start int64
	for _, count := range data.GetTopks() {
		if count < 0 || start+count > total {
			return data, nil
		}
		for row := start + 1; row < start+count; row++ {
			if rowLess(row, row-1) {
				needsSort = true
				break
			}
		}
		if needsSort {
			break
		}
		start += count
	}
	if !needsSort {
		return data, nil
	}

	order := make([]int64, total)
	for i := range order {
		order[i] = int64(i)
	}
	start = 0
	for _, count := range data.GetTopks() {
		if count > 1 {
			sub := order[start : start+count]
			sort.SliceStable(sub, func(i, j int) bool {
				return rowLess(sub[i], sub[j])
			})
		}
		start += count
	}

	sorted := &schemapb.SearchResultData{
		NumQueries:       data.GetNumQueries(),
		TopK:             data.GetTopK(),
		Topks:            data.GetTopks(),
		Ids:              &schemapb.IDs{},
		Scores:           make([]float32, 0, len(order)),
		FieldsData:       typeutil.PrepareResultFieldData(data.GetFieldsData(), total),
		OutputFields:     data.GetOutputFields(),
		PrimaryFieldName: data.GetPrimaryFieldName(),
		AllSearchCount:   data.GetAllSearchCount(),
		Recalls:          data.GetRecalls(),
	}
	var computer *typeutil.FieldDataIdxComputer
	if len(sorted.FieldsData) > 0 {
		computer = typeutil.NewFieldDataIdxComputer(data.GetFieldsData())
	}
	for _, rowIdx := range order {
		typeutil.AppendPKs(sorted.Ids, typeutil.GetPK(data.GetIds(), rowIdx))
		sorted.Scores = append(sorted.Scores, scores[rowIdx])
		if computer != nil {
			typeutil.AppendFieldData(sorted.FieldsData, data.GetFieldsData(), rowIdx, computer.Compute(rowIdx)...)
		}
		if data.GetElementIndices() != nil {
			if sorted.ElementIndices == nil {
				sorted.ElementIndices = &schemapb.LongArray{Data: make([]int64, 0, len(order))}
			}
			sorted.ElementIndices.Data = append(sorted.ElementIndices.Data, elems[rowIdx])
		}
	}
	if field := data.GetGroupByFieldValue(); field != nil {
		reordered, err := permuteGroupByFieldData(field, order)
		if err != nil {
			return nil, err
		}
		sorted.GroupByFieldValue = reordered
	}
	if fields := data.GetGroupByFieldValues(); len(fields) > 0 {
		sorted.GroupByFieldValues = make([]*schemapb.FieldData, 0, len(fields))
		for _, field := range fields {
			reordered, err := permuteGroupByFieldData(field, order)
			if err != nil {
				return nil, err
			}
			sorted.GroupByFieldValues = append(sorted.GroupByFieldValues, reordered)
		}
	}
	return sorted, nil
}

func permuteGroupByFieldData(field *schemapb.FieldData, order []int64) (*schemapb.FieldData, error) {
	iter := typeutil.GetDataIterator(field)
	builder, err := typeutil.NewFieldDataBuilder(field.GetType(), true, len(order))
	if err != nil {
		return nil, err
	}
	valid := typeutil.GetFieldDataValidData(field)
	var newValid []bool
	if len(valid) != 0 {
		newValid = make([]bool, len(order))
	}
	for i, row := range order {
		builder.Add(iter(int(row)))
		if len(valid) != 0 {
			newValid[i] = valid[row]
		}
	}
	out := builder.Build()
	out.FieldId, out.FieldName = field.GetFieldId(), field.GetFieldName()
	if len(newValid) != 0 {
		typeutil.SetFieldDataValidData(out, newValid)
	}
	return out, nil
}

func (t *SearchTask) openSearchStream(ctx context.Context, qn types.QueryNodeClient, nodeID int64, channel string, chunkBytes int32) (*grpcSearchStream, error) {
	req := t.shardSearchRequest(nodeID, channel)
	pullCredits := searchreducestream.PullCreditsEnabled(ctx)
	strictPhase1 := searchreducestream.StrictGroupPhase1OnlyEnabled(ctx)
	if strictPhase1 {
		req.EnableExprCache = true
	}
	ctx = retry.WithMaxAttemptsContext(ctx, 1)
	rpcCtx, cancel := context.WithCancel(ctx)
	if pullCredits {
		rpcCtx = searchreducestream.WithPullCredits(rpcCtx)
	}
	if strictPhase1 {
		rpcCtx = searchreducestream.WithStrictGroupPhase1Only(rpcCtx)
	}
	rpc, err := qn.SearchStream(rpcCtx)
	if err == nil {
		err = rpc.Send(&querypb.SearchStreamRequest{Request: req, ChunkBytes: chunkBytes})
	}
	if err == nil && !pullCredits {
		err = rpc.CloseSend()
	}
	var first *internalpb.SearchResults
	if err == nil || (rpc != nil && errors.Is(err, io.EOF)) {
		// Include the first Chunk in leader selection: a successful gRPC open
		// does not tell us whether the delegator accepted and ran the Search.
		first, err = rpc.Recv()
	}
	if status.Code(err) == codes.Unimplemented {
		// During a rolling upgrade, an older leader can serve its unary result.
		cancel()
		rpc = nil
		pullCredits = false
		first, err = qn.Search(ctx, req)
	}
	if err != nil {
		cancel()
		if ctx.Err() == nil {
			t.shardClientMgr.InvalidateShardLeaderCache([]int64{t.GetCollectionID()})
		}
		if errors.Is(err, io.EOF) {
			return nil, merr.WrapErrServiceInternalMsg("leader SearchStream ended without a result")
		}
		return nil, err
	}
	if first == nil {
		cancel()
		return nil, merr.WrapErrServiceInternalMsg("leader returned no Search result")
	}
	if !merr.Ok(first.GetStatus()) {
		cancel()
		err := merr.Error(first.GetStatus())
		if first.GetStatus().GetErrorCode() == commonpb.ErrorCode_NotShardLeader || errors.Is(err, merr.ErrCollectionNotLoaded) {
			t.shardClientMgr.InvalidateShardLeaderCache([]int64{t.GetCollectionID()})
		}
		return nil, err
	}
	phase1Supported := false
	if rpc != nil && strictPhase1 {
		if hdr, hdrErr := rpc.Header(); hdrErr == nil {
			phase1Supported = searchreducestream.HasStrictGroupPhase1SupportedHeader(hdr)
		}
	}
	t.queryChannelsNode.Insert(channel, nodeID)
	stream := &grpcSearchStream{
		rpc:             rpc,
		first:           first,
		cancel:          cancel,
		pullCredits:     pullCredits,
		phase1Supported: phase1Supported,
	}
	stream.chunksReceived.Store(1)
	if rpc != nil && first.GetIsAdvanced() && first.GetCostAggregation() == nil {
		// A streaming Hybrid leader sends per-sub-search Chunks before all
		// sub-searches finish; its combined cost arrives in the trailing summary.
		stream.reportCost = func(cost *internalpb.CostAggregation) { t.lb.UpdateCostMetrics(nodeID, cost) }
	} else {
		t.lb.UpdateCostMetrics(nodeID, first.GetCostAggregation())
	}
	return stream, nil
}

// grpcSearchStream retains the first Chunk read inside the leader retry
// callback. Once returned to the reducer, it never retries an individual RPC.
type grpcSearchStream struct {
	rpc             querypb.QueryNode_SearchStreamClient
	first           *internalpb.SearchResults
	cancel          context.CancelFunc
	pullCredits     bool
	phase1Supported bool
	phase1Truncated atomic.Bool
	chunksReceived  atomic.Int64
	reportCost      func(*internalpb.CostAggregation) // Only set for a live Hybrid leader until its summary arrives.
}

func countConsumedRemoteChunks(streams []searchreducestream.ReduceStream) int64 {
	var total int64
	for _, s := range streams {
		if gs, ok := s.(*grpcSearchStream); ok {
			total += gs.chunksReceived.Load()
		}
	}
	return total
}

func (s *grpcSearchStream) StrictGroupPhase1Supported() bool {
	return s.phase1Supported
}

func (s *grpcSearchStream) StrictGroupPhase1Truncated() bool {
	return s.phase1Truncated.Load()
}

func (s *grpcSearchStream) TryRecv() (*internalpb.SearchResults, bool, error) {
	if s.first != nil {
		first := s.first
		s.first = nil
		return first, true, nil
	}
	if s.rpc == nil {
		return nil, true, io.EOF
	}
	return nil, false, nil
}

func (s *grpcSearchStream) Recv() (*internalpb.SearchResults, error) {
	if chunk, ok, err := s.TryRecv(); ok {
		return chunk, err
	}
	if s.pullCredits {
		// Send an empty SearchStreamRequest doorbell (+1 credit). Ignore send
		// errors (such as io.EOF on an older push-mode leader that already
		// finished) so rpc.Recv() returns the authoritative chunk, EOF, or error.
		_ = s.rpc.Send(&querypb.SearchStreamRequest{})
	}
	chunk, err := s.rpc.Recv()
	if err == nil {
		s.chunksReceived.Add(1)
	}
	if errors.Is(err, io.EOF) && searchreducestream.HasStrictGroupPhase1TruncatedTrailer(s.rpc.Trailer()) {
		s.phase1Truncated.Store(true)
	}
	if cost := chunk.GetCostAggregation(); err == nil && s.reportCost != nil && cost != nil {
		s.reportCost(cost)
		s.reportCost = nil
	}
	return chunk, err
}

func (s *grpcSearchStream) Close() error {
	s.cancel()
	return nil
}

func (s *grpcSearchStream) Interrupt() (*internalpb.SearchResults, error) {
	return nil, merr.ErrServiceUnimplemented
}
