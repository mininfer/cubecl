//! Integration with Metal buffers and residency sets owned by the application.
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandQueue, MTLDevice, MTLResidencySet, MTLResource};
use std::sync::{Mutex, OnceLock};

/// Map the GPU address of a dedicated 256-byte tag to a backing buffer and byte offset.
pub type ExternalBufferResolver = fn(
    &ProtocolObject<dyn MTLDevice>,
    u64,
) -> Option<(Retained<ProtocolObject<dyn MTLBuffer>>, u64)>;

static RESOLVER: OnceLock<ExternalBufferResolver> = OnceLock::new();

/// Install the application's external-buffer resolver for kernel bindings.
pub fn set_external_buffer_resolver(resolver: ExternalBufferResolver) {
    let _ = RESOLVER.set(resolver);
}

pub(crate) fn resolve(
    buffer: &ProtocolObject<dyn MTLBuffer>,
) -> Option<(Retained<ProtocolObject<dyn MTLBuffer>>, u64)> {
    if buffer.length() != 256 {
        return None;
    }
    RESOLVER.get()?(&buffer.device(), buffer.gpuAddress())
}

struct ResidencySet(Retained<ProtocolObject<dyn MTLResidencySet>>);
// SAFETY: retained Metal residency sets may be shared between queues; membership
// changes made by this registry are serialized by REGISTRY.
unsafe impl Send for ResidencySet {}

#[derive(Default)]
struct Registry {
    queues: Vec<(u64, Retained<ProtocolObject<dyn MTLCommandQueue>>)>,
    sets: Vec<(u64, ResidencySet)>,
}

static REGISTRY: Mutex<Registry> = Mutex::new(Registry {
    queues: Vec::new(),
    sets: Vec::new(),
});

pub(crate) fn register_queue(
    device: &ProtocolObject<dyn MTLDevice>,
    queue: &Retained<ProtocolObject<dyn MTLCommandQueue>>,
) {
    let id = device.registryID();
    let mut registry = REGISTRY.lock().unwrap();
    for (_, set) in registry.sets.iter().filter(|(dev, _)| *dev == id) {
        queue.addResidencySet(&set.0);
    }
    registry.queues.push((id, queue.clone()));
}

pub(crate) fn unregister_queue(queue: &Retained<ProtocolObject<dyn MTLCommandQueue>>) {
    REGISTRY
        .lock()
        .unwrap()
        .queues
        .retain(|(_, q)| Retained::as_ptr(q) != Retained::as_ptr(queue));
}

/// Attach a residency set to current and future CubeCL queues for this device.
pub fn attach_residency_set(
    device: &ProtocolObject<dyn MTLDevice>,
    set: &Retained<ProtocolObject<dyn MTLResidencySet>>,
) {
    let id = device.registryID();
    let mut registry = REGISTRY.lock().unwrap();
    if registry
        .sets
        .iter()
        .any(|(dev, s)| *dev == id && Retained::as_ptr(&s.0) == Retained::as_ptr(set))
    {
        return;
    }
    for (_, q) in registry.queues.iter().filter(|(dev, _)| *dev == id) {
        q.addResidencySet(set);
    }
    registry.sets.push((id, ResidencySet(set.clone())));
}

/// Detach a previously registered residency set from the device's CubeCL queues.
pub fn detach_residency_set(
    device: &ProtocolObject<dyn MTLDevice>,
    set: &ProtocolObject<dyn MTLResidencySet>,
) {
    let id = device.registryID();
    let mut registry = REGISTRY.lock().unwrap();
    let Some(i) = registry
        .sets
        .iter()
        .position(|(dev, s)| *dev == id && std::ptr::eq(&*s.0, set))
    else {
        return;
    };
    for (_, q) in registry.queues.iter().filter(|(dev, _)| *dev == id) {
        q.removeResidencySet(set);
    }
    registry.sets.swap_remove(i);
}
