//go:build !unix

package vector

// lockStoreDir is a no-op without flock(2): the per-backend mutex still
// serialises a process's own operations and the generation file still makes
// a process reload after another one wrote, but two processes writing at the
// same instant are not excluded on this platform (a documented limitation).
func lockStoreDir(string) (func(), error) { return func() {}, nil }
