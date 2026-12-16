//! Backends, graph contexts, the scheduler that runs them, and backend-resident buffers that
//! outlive a graph (cross-attention K/V, the decoder's self-attention cache).

use std::ptr;

use crate::{sys, Error, Result};

pub(crate) const GRAPH_NODES: usize = 16384;

/// Thread count for the CPU backend: `COHERE_THREADS`, else 4/5 of the cores.
pub(crate) fn cpu_threads() -> i32 {
    std::env::var("COHERE_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|threads| *threads > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|count| (count.get() * 4 / 5).max(1))
                .unwrap_or(4)
        })
        .min(i32::MAX as usize) as i32
}

/// Loads dynamically-built backends once per process (a no-op on static builds such as macOS).
fn load_backends_once() {
    static LOAD: std::sync::Once = std::sync::Once::new();
    LOAD.call_once(|| unsafe { sys::ggml_backend_load_all() });
}

/// Sets the thread count through the backend registry (the direct CPU symbol does not exist in
/// GGML_BACKEND_DL builds, where the CPU backend is a loadable module).
unsafe fn set_backend_n_threads(backend: sys::ggml_backend_t, n_threads: i32) {
    let dev = sys::ggml_backend_get_device(backend);
    if dev.is_null() {
        return;
    }
    let reg = sys::ggml_backend_dev_backend_reg(dev);
    if reg.is_null() {
        return;
    }
    let addr = sys::ggml_backend_reg_get_proc_address(reg, c"ggml_backend_set_n_threads".as_ptr());
    if !addr.is_null() {
        let set_n_threads: sys::ggml_backend_set_n_threads_t = std::mem::transmute(addr);
        if let Some(set_n_threads) = set_n_threads {
            set_n_threads(backend, n_threads);
        }
    }
}

pub(crate) unsafe fn init_cpu_backend(n_threads: i32) -> sys::ggml_backend_t {
    load_backends_once();
    let backend = sys::ggml_backend_init_by_type(sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_CPU, ptr::null());
    if !backend.is_null() {
        set_backend_n_threads(backend, n_threads);
    }
    backend
}

/// The first GPU backend, or an integrated one (unified-memory GPUs such as GB10 report IGPU).
pub(crate) unsafe fn init_gpu_backend() -> sys::ggml_backend_t {
    load_backends_once();
    let backend = sys::ggml_backend_init_by_type(sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU, ptr::null());
    if !backend.is_null() {
        return backend;
    }
    sys::ggml_backend_init_by_type(sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU, ptr::null())
}

/// A graph and the (no_alloc) context its nodes live in.
pub(crate) struct Graph {
    pub ctx: *mut sys::ggml_context,
    pub graph: *mut sys::ggml_cgraph,
}

impl Graph {
    pub fn new() -> Result<Self> {
        let mem_size =
            unsafe { sys::ggml_tensor_overhead() * GRAPH_NODES * 2 + sys::ggml_graph_overhead_custom(GRAPH_NODES, false) };
        let ctx = unsafe {
            sys::ggml_init(sys::ggml_init_params {
                mem_size,
                mem_buffer: ptr::null_mut(),
                no_alloc: true,
            })
        };
        if ctx.is_null() {
            return Err(Error::Ggml("ggml_init"));
        }
        let graph = unsafe { sys::ggml_new_graph_custom(ctx, GRAPH_NODES, false) };
        if graph.is_null() {
            unsafe { sys::ggml_free(ctx) };
            return Err(Error::Ggml("ggml_new_graph_custom"));
        }
        Ok(Self { ctx, graph })
    }

    pub unsafe fn input(&self, tensor: *mut sys::ggml_tensor) -> *mut sys::ggml_tensor {
        sys::ggml_set_input(tensor);
        tensor
    }

    pub unsafe fn output(&mut self, tensor: *mut sys::ggml_tensor) {
        sys::ggml_set_output(tensor);
        sys::ggml_build_forward_expand(self.graph, tensor);
    }

    pub unsafe fn expand(&mut self, tensor: *mut sys::ggml_tensor) {
        sys::ggml_build_forward_expand(self.graph, tensor);
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe { sys::ggml_free(self.ctx) }
    }
}

/// Graph input data.
pub(crate) enum Input<'a> {
    F32(&'a [f32]),
    I32(&'a [i32]),
}

/// Runs graphs on the model's backend, with the CPU as the fallback for ops the GPU lacks.
pub(crate) struct Runtime {
    sched: sys::ggml_backend_sched_t,
    /// The GPU backend when there is a CPU fallback behind it.
    gpu: Option<sys::ggml_backend_t>,
}

impl Runtime {
    pub fn new(main: sys::ggml_backend_t, cpu: Option<sys::ggml_backend_t>) -> Result<Self> {
        let mut backends = vec![main];
        backends.extend(cpu);
        let sched = unsafe {
            sys::ggml_backend_sched_new(
                backends.as_mut_ptr(),
                ptr::null_mut(),
                backends.len() as i32,
                GRAPH_NODES,
                false,
                false,
            )
        };
        if sched.is_null() {
            return Err(Error::Ggml("ggml_backend_sched_new"));
        }
        Ok(Self {
            sched,
            gpu: cpu.map(|_| main),
        })
    }

    /// Allocates the graph, uploads the inputs and computes it.
    pub unsafe fn compute(&self, graph: &Graph, inputs: &[(*mut sys::ggml_tensor, Input<'_>)]) -> Result<()> {
        sys::ggml_backend_sched_reset(self.sched);
        if std::env::var_os("COHERE_DEBUG_OPS").is_some() {
            let be = sys::ggml_backend_sched_get_backend(self.sched, 0);
            for i in 0..sys::ggml_graph_n_nodes(graph.graph) {
                let node = sys::ggml_graph_node(graph.graph, i);
                if !sys::ggml_backend_supports_op(be, node) {
                    let op = std::ffi::CStr::from_ptr(sys::ggml_op_desc(node)).to_string_lossy();
                    let (a, b) = ((*node).src[0], (*node).src[1]);
                    eprintln!(
                        "[cohere][ops] unsupported on backend 0: node {i} {op} a={:?}/{} b={:?}/{} bcont={}",
                        (*a).ne,
                        (*a).type_,
                        (*b).ne,
                        (*b).type_,
                        sys::ggml_is_contiguous(b)
                    );
                }
            }
        }
        // The scheduler leaves a weightless op that reads only a graph input on the CPU: the word
        // boundary head's mel transpose would cost a CPU split. Pin it to the GPU.
        if let Some(gpu) = self.gpu {
            let mel_t = sys::ggml_graph_get_tensor(graph.graph, c"mel_t".as_ptr());
            if !mel_t.is_null() && sys::ggml_backend_supports_op(gpu, mel_t) {
                sys::ggml_backend_sched_set_tensor_backend(self.sched, mel_t, gpu);
            }
        }
        if !sys::ggml_backend_sched_alloc_graph(self.sched, graph.graph) {
            return Err(Error::Ggml("ggml_backend_sched_alloc_graph"));
        }
        for (tensor, data) in inputs {
            let (ptr, bytes) = match data {
                Input::F32(v) => (v.as_ptr().cast::<std::ffi::c_void>(), std::mem::size_of_val(*v)),
                Input::I32(v) => (v.as_ptr().cast::<std::ffi::c_void>(), std::mem::size_of_val(*v)),
            };
            if bytes != sys::ggml_nbytes(*tensor) {
                return Err(Error::Ggml("graph input size mismatch"));
            }
            sys::ggml_backend_tensor_set(*tensor, ptr, 0, bytes);
        }
        let status = sys::ggml_backend_sched_graph_compute(self.sched, graph.graph);
        if status == sys::ggml_status_GGML_STATUS_SUCCESS {
            Ok(())
        } else {
            Err(Error::Ggml("ggml graph compute"))
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        unsafe { sys::ggml_backend_sched_free(self.sched) }
    }
}

/// Copies an F32 tensor's data to the host.
pub(crate) unsafe fn read_f32(tensor: *mut sys::ggml_tensor) -> Vec<f32> {
    let mut out = vec![0f32; sys::ggml_nelements(tensor) as usize];
    sys::ggml_backend_tensor_get(tensor, out.as_mut_ptr().cast(), 0, out.len() * 4);
    out
}

/// Tensors allocated once on a backend and kept across graphs.
pub(crate) struct Persistent {
    pub ctx: *mut sys::ggml_context,
    buffer: sys::ggml_backend_buffer_t,
}

impl Persistent {
    /// `make` creates the tensors in the given context; they are then allocated (zeroed) on `backend`.
    pub unsafe fn new(backend: sys::ggml_backend_t, n_tensors: usize, make: impl FnOnce(*mut sys::ggml_context)) -> Result<Self> {
        let ctx = sys::ggml_init(sys::ggml_init_params {
            mem_size: sys::ggml_tensor_overhead() * (n_tensors + 1),
            mem_buffer: ptr::null_mut(),
            no_alloc: true,
        });
        if ctx.is_null() {
            return Err(Error::Ggml("ggml_init (persistent)"));
        }
        make(ctx);
        let buffer = sys::ggml_backend_alloc_ctx_tensors(ctx, backend);
        if buffer.is_null() {
            sys::ggml_free(ctx);
            return Err(Error::Ggml("persistent buffer allocation"));
        }
        sys::ggml_backend_buffer_clear(buffer, 0);
        Ok(Self { ctx, buffer })
    }
}

impl Drop for Persistent {
    fn drop(&mut self) {
        unsafe {
            sys::ggml_backend_buffer_free(self.buffer);
            sys::ggml_free(self.ctx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn executes_a_scheduled_graph() {
        unsafe {
            let cpu = init_cpu_backend(2);
            assert!(!cpu.is_null());
            {
                let runtime = Runtime::new(cpu, None).unwrap();
                let mut graph = Graph::new().unwrap();
                let a = graph.input(sys::ggml_new_tensor_1d(graph.ctx, sys::ggml_type_GGML_TYPE_F32, 4));
                let b = graph.input(sys::ggml_new_tensor_1d(graph.ctx, sys::ggml_type_GGML_TYPE_F32, 4));
                let out = sys::ggml_add(graph.ctx, a, b);
                graph.output(out);
                runtime
                    .compute(
                        &graph,
                        &[(a, Input::F32(&[1., 2., 3., 4.])), (b, Input::F32(&[4., 3., 2., 1.]))],
                    )
                    .unwrap();
                assert_eq!(read_f32(out), vec![5.0f32; 4]);
            }
            sys::ggml_backend_free(cpu);
        }
    }
}
