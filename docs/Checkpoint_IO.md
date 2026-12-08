# Checkpoint I/O

Training uses Lightning's native checkpoint backend by default. To opt an
individual run into atomic local checkpoint saves, select the trainer config:

```bash
train data=sciplex3_10umol_24h_hvg_clean trainer=atomic_local
```

`AtomicLocalCheckpointIO` is a `TorchCheckpointIO` subclass. It recognizes
local paths through fsspec, including `Path`, string, and `file://` paths, and
streams `torch.save` directly to a uniquely named temporary file in the target
directory. Nonlocal filesystems use Lightning's native save path. Checkpoint
loading and removal also remain native. The default trainer config and runs
without `trainer=atomic_local` are unchanged.

The file is flushed and fsynced before `os.replace`, so serialization, write,
flush, file-fsync, or replace failures leave an existing destination untouched;
the current call removes only its own temporary file. A new checkpoint has
mode `0600`; replacing an existing regular file preserves its permission bits.
ACLs and extended attributes are not copied. Replacing a symlink replaces the
link itself, not its target; replacing one name of a hardlinked file leaves
other links on the old inode. A process killed before replacement can leave a
`.checkpoint-*.tmp` orphan, which later saves do not automatically sweep.

Parent-directory fsync happens after replacement. If that fsync fails, the new
checkpoint is already visible and the save raises; durability across a sudden
power loss is then uncertain. Atomic visibility and fsync guarantees also
depend on the underlying filesystem. Do not assume equivalent guarantees on
network filesystems such as NFS or SMB.

The backend preserves Lightning's full checkpoint dictionary, including model,
optimizer, scheduler, callback, and custom state; it does not switch to
weights-only checkpoints or change checkpoint cadence/selection. It makes no
speedup promise. Any matched throughput or large-I/O pilot is a separate
authorization gate.
