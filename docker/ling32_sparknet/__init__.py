"""Minimal vLLM general plugin wiring sparknet v0.6.0 one-shot RoCE collectives for Ling-3.2-flash."""
import logging
import os

logger = logging.getLogger("vllm.ling32_sparknet")
_PATCHED = False


def register():
    global _PATCHED
    if _PATCHED:
        return
    if os.environ.get("LING32_SPARKNET", "0").strip().lower() not in ("1", "true", "yes", "on"):
        return
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

    sparknet_logger = logging.getLogger("sparknet.integration.vllm.roce_all_reduce")
    vllm_logger = logging.getLogger("vllm")
    if not sparknet_logger.hasHandlers() and vllm_logger.handlers:
        for h in vllm_logger.handlers:
            sparknet_logger.addHandler(h)
        sparknet_logger.setLevel(vllm_logger.getEffectiveLevel())

    orig_init = CudaCommunicator.__init__
    orig_all_reduce = CudaCommunicator.all_reduce
    orig_all_gather = CudaCommunicator.all_gather
    orig_destroy = CudaCommunicator.destroy

    def _patched_init(self, cpu_group, device=None, device_group=None, unique_name="",
                      global_ranks=None, global_world_size=None, tcp_store_group=None, use_all2all=False):
        orig_init(self, cpu_group=cpu_group, device=device, device_group=device_group,
                  unique_name=unique_name, global_ranks=global_ranks,
                  global_world_size=global_world_size, tcp_store_group=tcp_store_group,
                  use_all2all=use_all2all)
        self._sparknet_roce_comm = None
        if unique_name.split(":")[0] != "tp" or self.world_size <= 1:
            return
        from sparknet.integration.vllm import SparknetOneShotAllReduce
        from vllm.distributed.parallel_state import in_the_same_node_as

        comm = SparknetOneShotAllReduce(
            group=self.cpu_group,
            device_group=self.device_group,
            device=self.device,
            global_ranks=self.ranks,
            nccl_available=(self.pynccl_comm is not None and not self.pynccl_comm.disabled),
            in_the_same_node=in_the_same_node_as(self.cpu_group, source_rank=0),
        )
        comm.registers_graph_buffers = False
        if not comm.disabled:
            self._sparknet_roce_comm = comm
            self.ca_comm = comm
            self.symm_mem_comm = None
            self.fi_ar_comm = None
            self.fi_pcie_ipc_ar_comm = None
            self.use_torch_symm_mem = False
            self.use_flashinfer_allreduce = False
            self.use_flashinfer_pcie_ipc_allreduce = False
            if self.rank == 0:
                logger.info(
                    "ling32-sparknet: wired SparknetOneShotAllReduce on '%s' (AR <=%d B, AG <=%d B)",
                    self.unique_name or "tp",
                    comm.all_reduce_max_bytes,
                    comm.all_gather_max_bytes,
                )

    def _patched_all_reduce(self, input_):
        comm = getattr(self, "_sparknet_roce_comm", None)
        if comm is not None and not comm.disabled:
            if comm.should_custom_ar(input_):
                out = comm.custom_all_reduce(input_)
                if out is None:
                    raise RuntimeError("SparknetOneShotAllReduce returned None")
                return out
            out = self.pynccl_comm.all_reduce(input_)
            if out is None:
                raise RuntimeError("PyNCCL all_reduce returned None")
            return out
        return orig_all_reduce(self, input_)

    def _patched_all_gather(self, input_, dim=-1):
        comm = getattr(self, "_sparknet_roce_comm", None)
        if comm is not None and not comm.disabled:
            norm_dim = dim + input_.dim() if dim < 0 else dim
            if comm.should_all_gather(input_, norm_dim):
                return comm.all_gather(input_, norm_dim)
        return orig_all_gather(self, input_, dim)

    def _patched_destroy(self):
        comm = getattr(self, "_sparknet_roce_comm", None)
        if comm is not None:
            try:
                comm.close()
            finally:
                self._sparknet_roce_comm = None
                if self.ca_comm is comm:
                    self.ca_comm = None
        orig_destroy(self)

    CudaCommunicator.__init__ = _patched_init
    CudaCommunicator.all_reduce = _patched_all_reduce
    CudaCommunicator.all_gather = _patched_all_gather
    CudaCommunicator.destroy = _patched_destroy
    _PATCHED = True
