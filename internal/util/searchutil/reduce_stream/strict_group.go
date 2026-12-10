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
	"sync/atomic"

	"google.golang.org/grpc/metadata"
)

const (
	// StrictGroupPhase1OnlyMetadataKey is the zero-proto gRPC outgoing metadata
	// header opting a Round 1 strict_group_size SearchStream /
	// SearchSegmentsStream into Phase-1-only execution.
	StrictGroupPhase1OnlyMetadataKey = "strict-group-phase1-only"

	// StrictGroupPhase1HeaderKey is the gRPC response header sent before Chunk 1
	// when a Worker or Delegator honored strict-group-phase1-only.
	StrictGroupPhase1HeaderKey            = "strict-group-phase1"
	StrictGroupPhase1HeaderSupportedValue = "supported"

	// StrictGroupPhase1TruncatedTrailerKey is the gRPC response trailer sent at
	// normal EOF when any segment stopped early due to
	// strict_group_phase1_candidate_weight.
	StrictGroupPhase1TruncatedTrailerKey = "strict-group-phase1-truncated"
)

type (
	strictGroupPhase1OnlyCtxKey      struct{}
	strictGroupPhase1OnlyLocalCtxKey struct{}
	strictGroupPhase1TrackerCtxKey   struct{}
)

// WithStrictGroupPhase1Only marks ctx for Round 1 strict_group_phase1_only and
// attaches the outgoing gRPC metadata header once.
func WithStrictGroupPhase1Only(ctx context.Context) context.Context {
	if ctx != nil {
		if enabled, ok := ctx.Value(strictGroupPhase1OnlyCtxKey{}).(bool); ok && enabled {
			return ctx
		}
	}
	ctx = context.WithValue(ctx, strictGroupPhase1OnlyCtxKey{}, true)
	return metadata.AppendToOutgoingContext(ctx, StrictGroupPhase1OnlyMetadataKey, "1")
}

// WithStrictGroupPhase1OnlyLocal marks a server-side ctx as executing Round 1
// strict_group_phase1_only without mutating outgoing metadata until a remote
// hop explicitly opens a child RPC.
func WithStrictGroupPhase1OnlyLocal(ctx context.Context) context.Context {
	return context.WithValue(ctx, strictGroupPhase1OnlyLocalCtxKey{}, true)
}

// StrictGroupPhase1OnlyFromIncoming reports whether incoming gRPC metadata
// carries strict-group-phase1-only: "1".
func StrictGroupPhase1OnlyFromIncoming(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	for _, v := range metadata.ValueFromIncomingContext(ctx, StrictGroupPhase1OnlyMetadataKey) {
		if v == "1" {
			return true
		}
	}
	return false
}

// StrictGroupPhase1OnlyEnabled reports whether ctx opted into Round 1
// strict_group_phase1_only via client, local server, or incoming gRPC metadata.
func StrictGroupPhase1OnlyEnabled(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	if enabled, ok := ctx.Value(strictGroupPhase1OnlyCtxKey{}).(bool); ok && enabled {
		return true
	}
	if enabled, ok := ctx.Value(strictGroupPhase1OnlyLocalCtxKey{}).(bool); ok && enabled {
		return true
	}
	return StrictGroupPhase1OnlyFromIncoming(ctx)
}

// HasStrictGroupPhase1SupportedHeader reports whether a gRPC response header
// confirms strict-group-phase1: supported.
func HasStrictGroupPhase1SupportedHeader(md metadata.MD) bool {
	for _, v := range md.Get(StrictGroupPhase1HeaderKey) {
		if v == StrictGroupPhase1HeaderSupportedValue {
			return true
		}
	}
	return false
}

// HasStrictGroupPhase1TruncatedTrailer reports whether a gRPC response trailer
// carries strict-group-phase1-truncated: "1".
func HasStrictGroupPhase1TruncatedTrailer(md metadata.MD) bool {
	for _, v := range md.Get(StrictGroupPhase1TruncatedTrailerKey) {
		if v == "1" {
			return true
		}
	}
	return false
}

// StrictGroupPhase1Meta is optionally implemented by ReduceStream hops (both
// local in-process streams and gRPC client streams) to expose zero-proto Round 1
// support and candidate-budget truncation without proto changes.
type StrictGroupPhase1Meta interface {
	StrictGroupPhase1Supported() bool
	StrictGroupPhase1Truncated() bool
}

// StrictGroupPhase1Tracker propagates Round 1 support and truncation flags from
// server-side Search execution back to the streaming gRPC handler (or
// LocalWorker wrapper) via context.
type StrictGroupPhase1Tracker struct {
	supported atomic.Bool
	truncated atomic.Bool
}

func NewStrictGroupPhase1Tracker() *StrictGroupPhase1Tracker {
	return &StrictGroupPhase1Tracker{}
}

func (t *StrictGroupPhase1Tracker) SetSupported(v bool) {
	if t != nil {
		t.supported.Store(v)
	}
}

func (t *StrictGroupPhase1Tracker) Supported() bool {
	return t != nil && t.supported.Load()
}

func (t *StrictGroupPhase1Tracker) MarkTruncated() {
	if t != nil {
		t.truncated.Store(true)
	}
}

func (t *StrictGroupPhase1Tracker) Truncated() bool {
	return t != nil && t.truncated.Load()
}

func WithStrictGroupPhase1Tracker(ctx context.Context, tracker *StrictGroupPhase1Tracker) context.Context {
	return context.WithValue(ctx, strictGroupPhase1TrackerCtxKey{}, tracker)
}

func StrictGroupPhase1TrackerFromContext(ctx context.Context) *StrictGroupPhase1Tracker {
	if ctx == nil {
		return nil
	}
	tracker, _ := ctx.Value(strictGroupPhase1TrackerCtxKey{}).(*StrictGroupPhase1Tracker)
	return tracker
}
