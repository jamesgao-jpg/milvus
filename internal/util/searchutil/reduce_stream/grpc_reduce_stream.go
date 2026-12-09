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

package reducestream

import (
	"context"
	"io"
	"strconv"

	"github.com/cockroachdb/errors"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"

	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// SearchStreamPullMetadataKey is the gRPC metadata header opting a
// bidirectional SearchStream / SearchSegmentsStream into pull pacing without
// adding proto fields. Its value is the initial Chunk credit count (e.g. "1").
const SearchStreamPullMetadataKey = "search-stream-pull"

type (
	pullCreditsCtxKey struct{}
	pullGateCtxKey    struct{}
)

// WithPullCredits marks ctx for pull-paced Search streams and attaches the
// outgoing gRPC metadata header once.
func WithPullCredits(ctx context.Context) context.Context {
	if ctx != nil {
		if enabled, ok := ctx.Value(pullCreditsCtxKey{}).(bool); ok && enabled {
			return ctx
		}
	}
	ctx = context.WithValue(ctx, pullCreditsCtxKey{}, true)
	return metadata.AppendToOutgoingContext(ctx, SearchStreamPullMetadataKey, "1")
}

// PullCreditsEnabled reports whether ctx opted into pull pacing (either as a
// client via WithPullCredits or on a server handling a pull-paced stream).
func PullCreditsEnabled(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	if enabled, ok := ctx.Value(pullCreditsCtxKey{}).(bool); ok && enabled {
		return true
	}
	return PullGateFromContext(ctx) != nil
}

// PullGate paces a server-side bidirectional Search stream so each Chunk pull
// waits for an explicit credit before reading the next Chunk from its source.
// A nil PullGate represents legacy push mode and is a no-op.
type PullGate struct {
	recv    func() (*querypb.SearchStreamRequest, error)
	credits int64
}

// NewPullGate inspects the incoming gRPC metadata on stream.Context(). It
// returns nil when the client did not opt into pull pacing (legacy push mode).
func NewPullGate(stream interface {
	Context() context.Context
	Recv() (*querypb.SearchStreamRequest, error)
}) *PullGate {
	if stream == nil {
		return nil
	}
	vals := metadata.ValueFromIncomingContext(stream.Context(), SearchStreamPullMetadataKey)
	if len(vals) == 0 {
		return nil
	}
	initial, err := strconv.ParseInt(vals[0], 10, 64)
	if err != nil || initial <= 0 {
		return nil
	}
	return &PullGate{
		recv:    stream.Recv,
		credits: initial,
	}
}

// Wait consumes one available credit or blocks on stream.Recv() for an empty
// follow-up SearchStreamRequest doorbell (+1 credit). Returns io.EOF if the
// client closed the send side cleanly, or the stream cancellation error.
func (g *PullGate) Wait() error {
	if g == nil {
		return nil
	}
	if g.credits > 0 {
		g.credits--
		return nil
	}
	_, err := g.recv()
	return err
}

// WithPullGate attaches gate to ctx so downstream stream loops (e.g.
// shardDelegator.reduceSearchStreams) wait for credits before pulling from
// child streams.
func WithPullGate(ctx context.Context, gate *PullGate) context.Context {
	if gate == nil {
		return ctx
	}
	return context.WithValue(ctx, pullGateCtxKey{}, gate)
}

// PullGateFromContext retrieves the PullGate attached by WithPullGate, or nil.
func PullGateFromContext(ctx context.Context) *PullGate {
	if ctx == nil {
		return nil
	}
	gate, _ := ctx.Value(pullGateCtxKey{}).(*PullGate)
	return gate
}

// WaitPullCredit waits for one credit on any PullGate attached to ctx.
func WaitPullCredit(ctx context.Context) error {
	return PullGateFromContext(ctx).Wait()
}

// OpenWorkerSearchStream checks the worker's first response before returning it
// to the reduction. An older worker can still provide one complete unary result.
func OpenWorkerSearchStream(ctx context.Context, client querypb.QueryNodeClient, req *querypb.SearchRequest, chunkBytes int32) (ReduceStream, error) {
	pullCredits := PullCreditsEnabled(ctx)
	rpcCtx, cancel := context.WithCancel(ctx)
	if pullCredits {
		rpcCtx = WithPullCredits(rpcCtx)
	}
	rpc, err := client.SearchSegmentsStream(rpcCtx)
	if err == nil {
		err = rpc.Send(&querypb.SearchStreamRequest{Request: req, ChunkBytes: chunkBytes})
	}
	if err == nil && !pullCredits {
		err = rpc.CloseSend()
	}
	var first *internalpb.SearchResults
	if err == nil || (rpc != nil && errors.Is(err, io.EOF)) {
		first, err = rpc.Recv()
	}
	if status.Code(err) == codes.Unimplemented {
		cancel()
		rpc = nil
		pullCredits = false
		first, err = client.SearchSegments(ctx, req)
	}
	if err == nil {
		if first == nil {
			err = merr.WrapErrServiceInternalMsg("worker SearchStream returned no result")
		} else {
			err = merr.Error(first.GetStatus())
		}
	} else if errors.Is(err, io.EOF) {
		err = merr.WrapErrServiceInternalMsg("worker SearchStream ended before its first Chunk")
	}
	if err != nil {
		cancel()
		return nil, err
	}
	return &grpcReduceStream{rpc: rpc, first: first, cancel: cancel, pullCredits: pullCredits}, nil
}

type grpcReduceStream struct {
	rpc         querypb.QueryNode_SearchSegmentsStreamClient
	first       *internalpb.SearchResults
	cancel      context.CancelFunc
	pullCredits bool
}

func (s *grpcReduceStream) TryRecv() (*internalpb.SearchResults, bool, error) {
	if s.first != nil {
		result := s.first
		s.first = nil
		return result, true, nil
	}
	if s.rpc == nil {
		return nil, true, io.EOF
	}
	return nil, false, nil
}

func (s *grpcReduceStream) Recv() (*internalpb.SearchResults, error) {
	if chunk, ok, err := s.TryRecv(); ok {
		return chunk, err
	}
	if s.pullCredits {
		// Send an empty SearchStreamRequest doorbell (+1 credit). Ignore send
		// errors (such as io.EOF on an older push-mode server that already
		// finished) so rpc.Recv() delivers the authoritative chunk, EOF, or
		// status error.
		_ = s.rpc.Send(&querypb.SearchStreamRequest{})
	}
	return s.rpc.Recv()
}

func (s *grpcReduceStream) Close() error {
	s.cancel()
	return nil
}

func (s *grpcReduceStream) Interrupt() (*internalpb.SearchResults, error) {
	return nil, merr.ErrServiceUnimplemented
}
