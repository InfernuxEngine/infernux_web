// Start the Player's device while Emscripten loads the Wasm image.
// Emdawn consumes the same promises and installs its ordinary error callbacks.
(() => {
    const forceFallbackAdapter =
        new URLSearchParams(globalThis.location.search).get("infernuxWebGpuAdapter") === "fallback";
    Module["infernuxForceFallbackAdapter"] = forceFallbackAdapter;
    const gpu = navigator.gpu;
    if (!gpu) return;

    const adapterRequest = gpu.requestAdapter({ forceFallbackAdapter });
    const limitKeys = [
        "maxStorageBuffersPerShaderStage",
        "maxComputeWorkgroupStorageSize",
        "maxComputeInvocationsPerWorkgroup",
        "maxComputeWorkgroupSizeX",
        "maxComputeWorkgroupSizeY",
        "maxComputeWorkgroupSizeZ",
        "maxStorageBufferBindingSize",
        "maxBufferSize",
        "maxUniformBufferBindingSize",
        "maxSampledTexturesPerShaderStage",
        "maxStorageTexturesPerShaderStage",
        "maxColorAttachmentBytesPerSample",
    ];
    const optionalFeatureNames = [
        "shader-f16",
        "subgroups",
        "timestamp-query",
        "float32-filterable",
    ];
    const deviceRequest = adapterRequest.then(adapter => {
        if (!adapter) return null;
        const limits = adapter.limits;
        const requiredLimits = {};
        for (const key of limitKeys) {
            if (limits && typeof limits[key] === "number")
                requiredLimits[key] = limits[key];
        }
        const requiredFeatures = optionalFeatureNames.filter(name => adapter.features?.has?.(name));
        return adapter.requestDevice({ requiredFeatures, requiredLimits });
    });
    // Startup can reject before the native request attaches its error handler.
    void deviceRequest.catch(() => {});
    const recipesUrl = Module["infernuxGraphicsRecipesUrl"];
    if (recipesUrl) prepareGraphics(recipesUrl, deviceRequest);

    Module["infernuxRequestAdapter"] = options => {
        if (options?.powerPreference || options?.featureLevel || options?.xrCompatible ||
            Boolean(options?.forceFallbackAdapter) !== forceFallbackAdapter)
            return gpu.requestAdapter(options);
        return adapterRequest;
    };
    Module["infernuxRequestDevice"] = async (adapter, descriptor) => {
        if (adapter !== await adapterRequest)
            return adapter.requestDevice(descriptor);
        delete Module["infernuxRequestAdapter"];
        delete Module["infernuxRequestDevice"];
        if (descriptor.label || descriptor.defaultQueue?.label)
            throw new Error("The startup WebGPU device already has its Player descriptor");
        const precreated = await deviceRequest;
        if (!precreated)
            return adapter.requestDevice(descriptor);
        for (const feat of descriptor.requiredFeatures ?? []) {
            if (!precreated.features?.has?.(feat))
                return adapter.requestDevice(descriptor);
        }
        for (const [key, val] of Object.entries(descriptor.requiredLimits ?? {})) {
            if (typeof val !== "number")
                continue;
            const actual = precreated.limits?.[key];
            if (typeof actual !== "number")
                continue;
            const isAlignment = key.startsWith("min");
            if (isAlignment ? actual > val : actual < val)
                return adapter.requestDevice(descriptor);
        }
        return precreated;
    };

    function prepareGraphics(url, deviceReady) {
        const objects = [];
        const references = new WeakMap();
        const pipelines = new Map();
        const methods = new Set(["createShaderModule", "createBindGroupLayout",
            "createPipelineLayout", "createRenderPipelineAsync"]);
        let owner;
        const lookup = (device, method, descriptor) =>
            owner === device ? pipelines.get(key(method, descriptor)) : undefined;
        Module["infernuxStartupGraphics"] = lookup;

        function encode(value) {
            if (value === null || typeof value !== "object") return value;
            if (Array.isArray(value)) return value.map(encode);
            if (Object.getPrototypeOf(value) !== Object.prototype)
                return {$ref: references.get(value) ?? -1};
            return Object.fromEntries(Object.keys(value).filter(name => name !== "label").sort()
                .map(name => [name, encode(value[name])]));
        }

        function decode(value) {
            if (value === null || typeof value !== "object") return value;
            if (Array.isArray(value)) return value.map(decode);
            if (Object.hasOwn(value, "$ref")) {
                const result = objects[value.$ref];
                if (!Number.isInteger(value.$ref) || !result || result instanceof Promise)
                    throw new Error("Invalid startup graphics dependency");
                return result;
            }
            return Object.fromEntries(Object.entries(value).map(([name, child]) => [name, decode(child)]));
        }

        function key(method, descriptor) {
            return method + "=" + JSON.stringify(encode(descriptor));
        }

        const archive = fetch(url).then(response => {
            if (!response.ok) throw new Error("HTTP " + response.status);
            const decoded = response.body.pipeThrough(new DecompressionStream("gzip"));
            return new Response(decoded).json();
        });
        Promise.all([archive, deviceReady]).then(async ([entries, device]) => {
            if (!device || Module["infernuxStartupGraphics"] !== lookup) return;
            device.pushErrorScope("validation");
            let validation;
            try {
                for (const {method, descriptor} of entries) {
                    if (!methods.has(method)) throw new Error("Unknown startup graphics command");
                    const nativeDescriptor = decode(descriptor);
                    const identity = key(method, nativeDescriptor);
                    const object = device[method](nativeDescriptor);
                    if (method === "createRenderPipelineAsync") void object.catch(() => {});
                    else references.set(object, objects.length);
                    objects.push(object);
                    pipelines.set(identity, object);
                }
            } finally {
                validation = await device.popErrorScope();
            }
            if (validation) throw validation;
            owner = device;
        }).catch(error => {
            if (Module["infernuxStartupGraphics"] === lookup) {
                delete Module["infernuxStartupGraphics"];
                console.warn("Could not prepare startup graphics: " + error.message);
            }
        });
    }
})();
