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

package reduce

import (
	"context"
	"errors"
	"io"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

type cancelableChildStream struct {
	started   chan struct{}
	canceled  chan struct{}
	release   <-chan struct{}
	closeOnce sync.Once
	closeErr  error
}

func (s *cancelableChildStream) Recv() (int, error) {
	close(s.started)
	<-s.canceled
	<-s.release
	return 0, context.Canceled
}

func (s *cancelableChildStream) Close() error {
	s.closeOnce.Do(func() { close(s.canceled) })
	return s.closeErr
}

func (*cancelableChildStream) Interrupt() (int, error) {
	panic("child receive scheduling must not call Interrupt")
}

func TestChildStreamsCancelAndClose(t *testing.T) {
	releaseContext, release := context.WithCancel(context.Background())
	defer release()
	child := &cancelableChildStream{
		started: make(chan struct{}), canceled: make(chan struct{}),
		release: releaseContext.Done(),
	}
	streams := NewChildStreams[int]([]ReduceStream[int]{child})
	received := make(chan error, 1)
	go func() {
		received <- streams.ReceiveUntilReady(func(int) bool { return false }, func(int, int) error {
			t.Error("canceled receive must not accept a Chunk")
			return nil
		})
	}()
	select {
	case <-child.started:
	case <-time.After(5 * time.Second):
		t.Fatal("child Recv did not start")
	}

	streams.Cancel()
	streams.Cancel()
	select {
	case err := <-received:
		require.ErrorIs(t, err, context.Canceled)
	case <-time.After(5 * time.Second):
		t.Fatal("Cancel did not wake the receive wait")
	}
	select {
	case <-child.canceled:
		t.Fatal("Cancel must not close a child before the owner unwinds")
	default:
	}

	closed := make(chan error, 1)
	go func() { closed <- streams.Close() }()
	select {
	case <-child.canceled:
	case <-time.After(5 * time.Second):
		t.Fatal("Close did not cancel the child")
	}
	select {
	case <-closed:
		t.Fatal("Close did not wait for the pending receive")
	default:
	}
	release()
	select {
	case err := <-closed:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("Close did not join the pending receive")
	}
	require.Empty(t, streams.completions)
	require.Equal(t, []bool{false}, streams.receiving)
	require.NoError(t, streams.Close())
	require.ErrorIs(t, streams.ReceiveUntilReady(func(int) bool { return true }, nil), context.Canceled)
}

func TestChildStreamsClosePreservesSingleErrorCode(t *testing.T) {
	closeErr := merr.WrapErrParameterInvalidMsg("child cleanup failed")
	child := &cancelableChildStream{canceled: make(chan struct{}), closeErr: closeErr}
	streams := NewChildStreams[int]([]ReduceStream[int]{child})
	err := streams.Close()
	require.ErrorIs(t, err, closeErr)
	require.Equal(t, int32(1100), merr.Status(err).GetCode())
	require.ErrorIs(t, streams.Close(), closeErr)
}

func TestChildStreamsClosePreservesMultipleErrors(t *testing.T) {
	first := merr.WrapErrParameterInvalidMsg("first cleanup failed")
	second := merr.WrapErrServiceInternalMsg("second cleanup failed")
	streams := NewChildStreams[int]([]ReduceStream[int]{
		&cancelableChildStream{canceled: make(chan struct{}), closeErr: first},
		&cancelableChildStream{canceled: make(chan struct{}), closeErr: second},
	})
	err := streams.Close()
	require.ErrorIs(t, err, first)
	require.ErrorIs(t, err, second)
}

type bufferedTryRecvStream struct {
	chunks    []int
	recvCalls int
	tryCalls  int
}

func (s *bufferedTryRecvStream) TryRecv() (int, bool, error) {
	s.tryCalls++
	if len(s.chunks) > 0 {
		v := s.chunks[0]
		s.chunks = s.chunks[1:]
		return v, true, nil
	}
	return 0, true, io.EOF
}

func (s *bufferedTryRecvStream) Recv() (int, error) {
	s.recvCalls++
	chunk, _, err := s.TryRecv()
	return chunk, err
}

func (*bufferedTryRecvStream) Close() error            { return nil }
func (*bufferedTryRecvStream) Interrupt() (int, error) { return 0, merr.ErrServiceUnimplemented }

func TestChildStreamsTryRecvDrainsBufferedWithoutSpawning(t *testing.T) {
	a := &bufferedTryRecvStream{chunks: []int{10}}
	b := &bufferedTryRecvStream{chunks: []int{20}}
	streams := NewChildStreams[int]([]ReduceStream[int]{a, b})
	defer streams.Close()

	got := make([]int, 2)
	has := make([]bool, 2)
	err := streams.ReceiveUntilReady(
		func(i int) bool { return has[i] },
		func(i int, chunk int) error {
			got[i] = chunk
			has[i] = true
			return nil
		},
	)
	require.NoError(t, err)
	require.Equal(t, []int{10, 20}, got)
	require.Zero(t, a.recvCalls, "buffered first Chunk should not spawn a Recv goroutine")
	require.Zero(t, b.recvCalls, "buffered first Chunk should not spawn a Recv goroutine")

	// Draining terminal non-blocking EOF should also avoid spawning Recv goroutines.
	has[0], has[1] = false, false
	require.NoError(t, streams.ReceiveUntilReady(
		func(i int) bool { return has[i] },
		func(int, int) error { t.Fatal("unexpected Chunk after EOF"); return nil },
	))
	require.Zero(t, a.recvCalls)
	require.Zero(t, b.recvCalls)
}

type scriptedPrefillStream struct {
	mu     sync.Mutex
	chunks []int
	err    error
	calls  atomic.Int32
	onCall func(call int)
	closed chan struct{}
	once   sync.Once
}

func (s *scriptedPrefillStream) Recv() (int, error) {
	n := int(s.calls.Add(1))
	if s.onCall != nil {
		s.onCall(n)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.chunks) > 0 {
		v := s.chunks[0]
		s.chunks = s.chunks[1:]
		return v, nil
	}
	if s.err != nil {
		return 0, s.err
	}
	return 0, io.EOF
}

func (s *scriptedPrefillStream) Close() error {
	s.once.Do(func() {
		if s.closed != nil {
			close(s.closed)
		}
	})
	return nil
}

func (*scriptedPrefillStream) Interrupt() (int, error) { return 0, merr.ErrServiceUnimplemented }

func TestChildStreamsPrefillOverlapsAndDefersErrors(t *testing.T) {
	t.Run("overlaps_active_sibling_and_delivers_prefetched_chunk", func(t *testing.T) {
		ch0Pull2Started := make(chan struct{})
		ch1PrefillStarted := make(chan struct{})
		releasePull2 := make(chan struct{})

		s0 := &scriptedPrefillStream{
			chunks: []int{10, 11},
			onCall: func(call int) {
				if call == 2 {
					close(ch0Pull2Started)
					<-releasePull2
				}
			},
		}
		s1 := &scriptedPrefillStream{
			chunks: []int{20, 21},
			onCall: func(call int) {
				if call == 2 {
					close(ch1PrefillStarted)
					<-releasePull2
				}
			},
		}
		s2 := &scriptedPrefillStream{chunks: []int{30, 31}}

		cs := NewChildStreams[int]([]ReduceStream[int]{s0, s1, s2})
		defer cs.Close()

		got := make([]int, 3)
		has := make([]bool, 3)
		prefillChecks := 0
		shouldPrefill := func(j int) bool {
			prefillChecks++
			return j == 1 // Only sibling 1 is past watermark; sibling 2 is cold.
		}

		// Pull #1: all children start empty; no prefill is launched.
		require.NoError(t, cs.ReceiveUntilReadyWithPrefill(
			func(i int) bool { return has[i] },
			func(i int, v int) error { got[i] = v; has[i] = true; return nil },
			shouldPrefill,
		))
		require.Equal(t, []int{10, 20, 30}, got)
		require.Equal(t, int32(1), s0.calls.Load())
		require.Equal(t, int32(1), s1.calls.Load())
		require.Equal(t, int32(1), s2.calls.Load())

		// Drain child 0 -> child 0 Recv(2) AND child 1 prefill Recv(2) must overlap!
		has[0] = false
		done := make(chan error, 1)
		go func() {
			done <- cs.ReceiveUntilReadyWithPrefill(
				func(i int) bool { return has[i] },
				func(i int, v int) error { got[i] = v; has[i] = true; return nil },
				shouldPrefill,
			)
		}()
		select {
		case <-ch0Pull2Started:
		case <-time.After(time.Second):
			t.Fatal("child 0 pull #2 did not start")
		}
		select {
		case <-ch1PrefillStarted:
		case <-time.After(time.Second):
			t.Fatal("active sibling 1 prefill did not overlap with child 0 pull #2")
		}
		close(releasePull2)
		require.NoError(t, <-done)
		require.Equal(t, 11, got[0])
		require.Equal(t, int32(1), s2.calls.Load(), "cold sibling 2 must not be prefilled")

		// Now drain child 1: it must receive its prefetched 21 without launching Recv(3).
		has[1] = false
		require.NoError(t, cs.ReceiveUntilReadyWithPrefill(
			func(i int) bool { return has[i] },
			func(i int, v int) error { got[i] = v; has[i] = true; return nil },
			func(int) bool { return false },
		))
		require.Equal(t, 21, got[1])
		require.Equal(t, int32(2), s1.calls.Load())
	})

	t.Run("defers_prefetched_error_until_sibling_drains", func(t *testing.T) {
		boom := errors.New("speculative boom")
		s0Release := make(chan struct{})
		s1ErrSent := make(chan struct{})
		s0 := &scriptedPrefillStream{
			chunks: []int{10, 11},
			onCall: func(call int) {
				if call == 2 {
					<-s0Release
				}
			},
		}
		s1 := &scriptedPrefillStream{
			chunks: []int{20},
			err:    boom,
			onCall: func(call int) {
				if call == 2 {
					close(s1ErrSent)
				}
			},
		}
		cs := NewChildStreams[int]([]ReduceStream[int]{s0, s1})
		defer cs.Close()

		has := make([]bool, 2)
		require.NoError(t, cs.ReceiveUntilReadyWithPrefill(
			func(i int) bool { return has[i] },
			func(i int, _ int) error { has[i] = true; return nil },
			func(int) bool { return false },
		))

		has[0] = false
		done := make(chan error, 1)
		go func() {
			done <- cs.ReceiveUntilReadyWithPrefill(
				func(i int) bool { return has[i] },
				func(i int, _ int) error { has[i] = true; return nil },
				func(j int) bool { return j == 1 },
			)
		}()
		<-s1ErrSent
		// Give s1's completion time to arrive before releasing s0.
		time.Sleep(10 * time.Millisecond)
		close(s0Release)
		require.NoError(t, <-done, "prefetched error on ready sibling must not fail before sibling drains")

		has[1] = false
		err := cs.ReceiveUntilReadyWithPrefill(
			func(i int) bool { return has[i] },
			func(i int, _ int) error { has[i] = true; return nil },
			func(int) bool { return false },
		)
		require.ErrorIs(t, err, boom)
	})
}
