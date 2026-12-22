package reduce

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/metadata"
)

func TestResourceDiagMetadataRoundTrip(t *testing.T) {
	cfg := ResourceDiagConfig{
		TraceID:          "trace-001",
		DelayMs:          200,
		DelayTargetQN:    "QueryNode(42)",
		CancelAfterChunk: 1,
		Attempt:          2,
		VChannel:         "ch-0",
	}
	outCtx := AppendResourceDiagOutgoingMetadata(context.Background(), cfg)
	md, ok := metadata.FromOutgoingContext(outCtx)
	require.True(t, ok)
	inCtx := metadata.NewIncomingContext(context.Background(), md)
	got := IncomingResourceDiagConfig(inCtx)
	require.Equal(t, cfg, got)
}

func TestBeforeCreditRunsOutsideSendMu(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	entered := make(chan struct{})
	var closeSendCalled bool
	var mu sync.Mutex

	s := &grpcReduceStream[int]{
		receivedOne: true,
		sendDoorbell: func() error {
			return nil
		},
		beforeCredit: func(creditNum int) {
			require.Equal(t, 2, creditNum)
			close(entered)
			<-ctx.Done()
		},
		recv: func() (int, error) {
			return 0, context.Canceled
		},
		closeSend: func() error {
			mu.Lock()
			closeSendCalled = true
			mu.Unlock()
			return nil
		},
		cancel: cancel,
	}

	doneRecv := make(chan error, 1)
	go func() {
		_, err := s.Recv()
		doneRecv <- err
	}()

	<-entered
	closeDone := make(chan error, 1)
	go func() {
		closeDone <- s.Close()
	}()

	select {
	case err := <-closeDone:
		require.NoError(t, err)
	case <-time.After(2 * time.Second):
		t.Fatal("Close deadlocked waiting for sendMu while beforeCredit was blocked")
	}
	require.ErrorIs(t, <-doneRecv, context.Canceled)
	mu.Lock()
	require.True(t, closeSendCalled)
	mu.Unlock()
}

func TestProxyDiagTryClaimDelay(t *testing.T) {
	d := NewProxyResourceDiag(ResourceDiagConfig{
		TraceID:       "t1",
		DelayMs:       50,
		DelayTargetQN: "QueryNode(7)",
	}, 1, 1000, 1, SearchStreamModeAnnIter)
	require.False(t, d.TryClaimDelay("QueryNode(5)"))
	require.True(t, d.TryClaimDelay("QueryNode(7)"))
	require.False(t, d.TryClaimDelay("QueryNode(7)"))
	require.Equal(t, "QueryNode(7)", d.DelayFiredWorker)
}
