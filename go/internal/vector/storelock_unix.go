//go:build unix

package vector

import (
	"os"
	"syscall"
)

// lockStoreDir takes an exclusive flock on lockPath and returns the release
// func. The lock serialises store operations ACROSS processes; callers add
// their own in-process mutex (flock is per open file description, so two
// goroutines of one process would not exclude each other through it alone).
func lockStoreDir(lockPath string) (func(), error) {
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return nil, err
	}
	for {
		err = syscall.Flock(int(f.Fd()), syscall.LOCK_EX)
		if err != syscall.EINTR {
			break
		}
	}
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	return func() {
		_ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
		_ = f.Close()
	}, nil
}
