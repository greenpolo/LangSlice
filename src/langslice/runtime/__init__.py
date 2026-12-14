"""How LangSlice runs on the machine: its cores, memory and GPU (:mod:`.machine`,
:mod:`.monitor`), the slots every process takes of them (:mod:`.slots`), where
a task runs (:mod:`.executor`: the engine service, threads or worker
processes), starting a process of LangSlice's own (:mod:`.processes`) and files
several processes share (:mod:`.files`).

The bottom layer: nothing here imports the rest of LangSlice.
"""
