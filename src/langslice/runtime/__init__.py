"""How LangSlice runs on the machine: its cores, memory and GPU, the processes it
starts, and the files several processes share.

The bottom layer: nothing here imports the rest of LangSlice.

- :mod:`.machine`: the cores, the memory, the first GPU, how many sections to
  work on at once (:func:`~.machine.map_sections`) and a library's global
  thread count, and the share of the memory each process's caches take
  (:func:`~.machine.sharers`).
- :mod:`.gpu`: the machine's GPU queue, a set of lock files every process
  takes a slot of (:func:`~.gpu.gpu_turn`), and the out-of-memory test.
- :mod:`.cores`: the machine's CPU queue, a lock file per core that every
  worker-pool task takes as many of as it keeps threads busy
  (:func:`~.cores.cpu_turn`).
- :mod:`.processes`: starting a LangSlice process of its own, telling whether
  a process still runs, and the one way a task crosses to another process (a
  module-level function and its pickled arguments in, ``(ok, value)`` out).
- :mod:`.pool`: worker processes that run those tasks and never the caller's
  script again (:class:`~.pool.WorkerPool`).
- :mod:`.service`: the machine's engine service, one process per LangSlice
  build that runs the engines' fits fairly across callers and keeps slow
  models loaded.
- :mod:`.files`: files another process may hold open (replaced, written whole,
  removed), and the JSON records of work another process may read
  (:class:`~.files.Records`).
"""
