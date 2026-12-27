# Device Specifications

Each `*.json` file in this directory declares one target SoC's CPU core topology
and pinning affinity, validated against
[`../schemas/device-spec.schema.json`](../schemas/device-spec.schema.json).

These files are the **single source of truth** for device configuration. They
were extracted from the old hardcoded `DeviceRegistry` table. The C++ runtime now
parses these files, embedded at build time, in
[`../platform/registry/conf.cpp`](../platform/registry/conf.cpp) (see
[`../docs/reports-for-human/rearchitecture.md`](../docs/reports-for-human/rearchitecture.md), Phase 2).

> Note: where the top-level `README.md` and the old `conf.cpp` table disagreed about a
> device's topology, **the `conf.cpp` table (the code that produced the published
> results) is authoritative** and is what these files reflect.

## Adding a new device

1. Find the device's id (for Android: `adb devices`).
2. Determine its core tiers (e.g. with the `bm-check-core-types` utility).
3. Create `devices/<id>.json`:

   ```json
   {
     "id": "<id>",
     "description": "Model / notes",
     "cores": [
       { "id": 0, "type": "little", "pinnable": true },
       { "id": 1, "type": "big",    "pinnable": true }
     ]
   }
   ```

   `type` is one of `little`, `medium`, `big`, `super`. `pinnable` marks whether
   the scheduler may pin a worker thread to that core.

   Optionally add a `"gpu"` object: `backend` (`cuda` or `vulkan`, required), plus the
   informational `name` and `subgroup_size` (see below).
4. Add the device's golden topology to `GOLDEN` in
   [`../scripts/validate_devices.py`](../scripts/validate_devices.py) so it is
   locked against future regressions.
5. Validate:

   ```bash
   uv run scripts/validate_devices.py
   ```

## GPU subgroup size is informational

`gpu.subgroup_size` does **not** configure anything. The Vulkan engine queries the
subgroup size of the GPU it selected at runtime (`VkPhysicalDeviceSubgroupProperties`,
pinned with `requiredSubgroupSize` where the device supports it) and specializes the
subgroup-dependent shaders with it. Neither `--device` nor this file selects a shader
variant. If the field is present and differs from the size the engine uses, the engine
logs a warning naming both values and carries on. Record the device's **default**
`subgroupSize` here (`SPDLOG_LEVEL=debug ./test-kiss-vk` prints it), or leave it out.
