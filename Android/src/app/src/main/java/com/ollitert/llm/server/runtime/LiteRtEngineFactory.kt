/*
 * Copyright 2025 Google LLC
 * Modifications Copyright 2025-2026 @NightMean (https://github.com/NightMean)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.ollitert.llm.server.runtime

import android.content.Context
import android.os.Environment
import android.os.StatFs
import android.util.Log
import com.google.ai.edge.litertlm.ActivationDataType
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.ExperimentalFlags
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.ModelInfo
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.SpeculativeDecodingConfig
import com.google.ai.edge.litertlm.SpeculativeDecodingMode
import com.google.ai.edge.litertlm.ToolProvider
import com.ollitert.llm.server.R
import com.ollitert.llm.server.common.DeviceHardwareProfile
import com.ollitert.llm.server.common.cleanUpLiteRtErrorMessage
import com.ollitert.llm.server.common.isPixelDevice
import com.ollitert.llm.server.common.ServerMetrics
import com.ollitert.llm.server.data.model.Accelerator
import com.ollitert.llm.server.data.prefs.ConfigKeys
import com.ollitert.llm.server.data.prefs.DEFAULT_MAX_TOKEN
import com.ollitert.llm.server.data.prefs.DEFAULT_TEMPERATURE
import com.ollitert.llm.server.data.prefs.DEFAULT_TOPK
import com.ollitert.llm.server.data.prefs.DEFAULT_TOPP
import com.ollitert.llm.server.data.prefs.DEFAULT_VISION_ACCELERATOR
import com.ollitert.llm.server.data.model.EventCategory
import com.ollitert.llm.server.data.prefs.LOG_ERROR_PREVIEW_LONG_CHARS
import com.ollitert.llm.server.data.prefs.LOG_ERROR_PREVIEW_SHORT_CHARS
import com.ollitert.llm.server.data.model.LogLevel
import com.ollitert.llm.server.data.prefs.MAX_UNCACHED_CPU_STORAGE_REQUIRED_BYTES
import com.ollitert.llm.server.data.prefs.MAX_UNCACHED_GPU_STORAGE_REQUIRED_BYTES
import com.ollitert.llm.server.data.prefs.MIN_STORAGE_FOR_MODEL_INIT_BYTES
import com.ollitert.llm.server.data.prefs.UNCACHED_CPU_STORAGE_OVERHEAD_RATIO
import com.ollitert.llm.server.data.prefs.UNCACHED_GPU_STORAGE_OVERHEAD_RATIO
import com.ollitert.llm.server.data.prefs.UNCACHED_STORAGE_HEADROOM_BYTES
import com.ollitert.llm.server.data.model.Model
import com.ollitert.llm.server.data.model.ModelCapability
import com.ollitert.llm.server.data.repository.RequestLogStore
import com.ollitert.llm.server.data.prefs.SAMPLER_SEED_CONFIG_KEY
import com.ollitert.llm.server.data.prefs.ServerPrefs
import com.ollitert.llm.server.data.prefs.bytesToMb
import com.ollitert.llm.server.data.prefs.configSpeculativeDecodingEnabled
import java.io.File
import kotlin.random.Random
import com.ollitert.llm.server.data.prefs.isVerboseDebugEnabled
private const val TAG = "OlliteRT.EngineFactory"

internal fun Map<String, Any>?.samplerSeedOrRandom(): Int =
  (this?.get(SAMPLER_SEED_CONFIG_KEY) as? Number)?.toInt()
    ?: Random.nextInt(1, Int.MAX_VALUE)

internal fun speculativeDecodingConfig(enabled: Boolean): SpeculativeDecodingConfig =
  SpeculativeDecodingConfig(
    mode = if (enabled) SpeculativeDecodingMode.ON else SpeculativeDecodingMode.OFF,
  )

object LiteRtEngineFactory {

  /**
   * Serializes access to the process-global conversation constrained-decoding flag.
   *
   * This flag is a JVM-wide static in the LiteRT SDK, but engine init runs on the
   * model-loader thread while conversation creation runs under the service's
   * inference lock on the executor thread (and a vision/audio reinit can overlap
   * a warmup load). Without this mutex, concurrent conversation creation or
   * benchmarking could read another operation's flag value.
   */
  private data class NativeFlagsSnapshot(
    val enableConversationConstrainedDecoding: Boolean,
    val enableBenchmark: Boolean,
  )

  private val nativeFlagScope = RestoredGlobalStateScope<NativeFlagsSnapshot>()

  @OptIn(ExperimentalApi::class)
  private fun captureExperimentalFlags(): NativeFlagsSnapshot = NativeFlagsSnapshot(
    enableConversationConstrainedDecoding = ExperimentalFlags.enableConversationConstrainedDecoding,
    enableBenchmark = ExperimentalFlags.enableBenchmark,
  )

  @OptIn(ExperimentalApi::class)
  private fun restoreExperimentalFlags(state: NativeFlagsSnapshot) {
    ExperimentalFlags.enableConversationConstrainedDecoding = state.enableConversationConstrainedDecoding
    ExperimentalFlags.enableBenchmark = state.enableBenchmark
  }

  /** Prevents a benchmark from observing a temporary conversation flag. */
  @OptIn(ExperimentalApi::class)
  internal fun <Value> withNativeFlagScope(action: () -> Value): Value = nativeFlagScope.run(
    capture = ::captureExperimentalFlags,
    restore = ::restoreExperimentalFlags,
  ) {
    action()
  }


  /**
   * Computes required free storage bytes before engine initialization.
   * Already-cached models only need the safety floor; uncached models need headroom
   * proportional to model size to materialize compiled shaders/packed weights.
   */
  internal fun requiredStorageBytesForModelInit(
    modelFileBytes: Long,
    hasPopulatedCache: Boolean,
    isCpuOnly: Boolean,
  ): Long {
    if (hasPopulatedCache) return MIN_STORAGE_FOR_MODEL_INIT_BYTES
    val safeSize = modelFileBytes.coerceAtLeast(0L)
    val overheadRatio = if (isCpuOnly) {
      UNCACHED_CPU_STORAGE_OVERHEAD_RATIO
    } else {
      UNCACHED_GPU_STORAGE_OVERHEAD_RATIO
    }
    val maxRequired = if (isCpuOnly) {
      MAX_UNCACHED_CPU_STORAGE_REQUIRED_BYTES
    } else {
      MAX_UNCACHED_GPU_STORAGE_REQUIRED_BYTES
    }
    val estimated = (safeSize * overheadRatio).toLong() + UNCACHED_STORAGE_HEADROOM_BYTES
    return estimated.coerceIn(MIN_STORAGE_FOR_MODEL_INIT_BYTES, maxRequired)
  }

  /** Validates model file integrity and preflight storage before native engine instantiation. */
  fun validateModelFileAndStorage(
    context: Context,
    model: Model,
    configOverrides: Map<String, Any>? = null,
  ): String? {
    val modelPath = model.getPath(context = context)
    val modelFile = File(modelPath)
    if (!modelFile.exists()) {
      return context.getString(R.string.error_model_file_not_found, modelFile.name)
    }
    val actualBytes = modelFile.length()
    if (actualBytes < 1024) {
      return context.getString(R.string.error_model_file_corrupted, actualBytes, modelFile.name)
    }
    // The catalog's size belongs to its latest revision, not older installed revisions.
    val latest = model.latestModelFile
    val isLatest = latest == null || (model.version == latest.commitHash && model.downloadFileName == latest.fileName)
    if (isLatest && !model.isZip && model.sizeInBytes > 0 && actualBytes != model.sizeInBytes) {
      Log.e(TAG, "Model file size mismatch: on-disk=$actualBytes, expected=${model.sizeInBytes}")
      return context.getString(R.string.error_model_file_size_mismatch, actualBytes, model.sizeInBytes)
    }

    val requestedAccelerator = (configOverrides?.get(ConfigKeys.ACCELERATOR.id) as? String)
      ?: model.getStringConfigValue(key = ConfigKeys.ACCELERATOR, defaultValue = Accelerator.GPU.label)
    val isCpuOnly = requestedAccelerator == Accelerator.CPU.label
    val hasCache = LiteRtCacheManager.hasPopulatedCache(context, model)
    val requiredBytes = requiredStorageBytesForModelInit(
      modelFileBytes = actualBytes,
      hasPopulatedCache = hasCache,
      isCpuOnly = isCpuOnly,
    )

    try {
      val stat = StatFs(Environment.getDataDirectory().path)
      val availableBytes = stat.availableBlocksLong * stat.blockSizeLong
      if (availableBytes < requiredBytes) {
        val availableMb = availableBytes.bytesToMb()
        val requiredMb = requiredBytes.bytesToMb()
        return context.getString(R.string.error_storage_insufficient, availableMb.toString(), requiredMb.toString())
      }
    } catch (e: Exception) {
      Log.w(TAG, "Failed to check storage before engine creation: ${e.message}")
    }
    return null
  }

  data class BackendResolution(
    val preferredBackend: Backend,
    val visionBackend: Backend,
    val effectiveAccelerator: String,
    val canFallbackToCpu: Boolean,
  )

  fun resolveBackends(
    context: Context,
    model: Model,
    configOverrides: Map<String, Any>?,
  ): BackendResolution {
    val accelerator = configOverrides?.let {
      (it[ConfigKeys.ACCELERATOR.id] as? String) ?: Accelerator.GPU.label
    } ?: model.getStringConfigValue(key = ConfigKeys.ACCELERATOR, defaultValue = Accelerator.GPU.label)

    val visionAccelerator = configOverrides?.let {
      (it[ConfigKeys.VISION_ACCELERATOR.id] as? String) ?: DEFAULT_VISION_ACCELERATOR.label
    } ?: model.getStringConfigValue(
      key = ConfigKeys.VISION_ACCELERATOR,
      defaultValue = DEFAULT_VISION_ACCELERATOR.label,
    )

    val gpuAccessible = GpuAvailability.isOpenClAccessible
    val canFallbackToCpu = model.accelerators.contains(Accelerator.CPU)
    val isTensorG4Plus = DeviceHardwareProfile.isCurrentDeviceTensorG4OrNewer()
    val hasTensorNpuDispatch = DeviceHardwareProfile.hasTensorNpuDispatchLibrary(
      context.applicationInfo.nativeLibraryDir,
    )

    Log.i(TAG, "Backend selection: requested=$accelerator, openCL=$gpuAccessible " +
      "(lib=${GpuAvailability.loadedLibraryName}), tensorG4+=$isTensorG4Plus, " +
      "tensorNpuDispatch=$hasTensorNpuDispatch, cpuFallbackAvailable=$canFallbackToCpu, " +
      "accelerators=${model.accelerators}")
    if (ServerPrefs.isVerboseDebugEnabled(context)) {
      RequestLogStore.addEvent(
        "Backend: requested=$accelerator, OpenCL=${if (gpuAccessible) "OK (${GpuAvailability.loadedLibraryName})" else "unavailable"}, " +
          "tensorG4+=$isTensorG4Plus, tensorNpuDispatch=$hasTensorNpuDispatch, " +
          "accelerators=${model.accelerators.map { it.label }}",
        level = LogLevel.DEBUG,
        modelName = model.name,
        category = EventCategory.MODEL,
      )
    }

    val effectiveAccelerator = BackendFallbackPlanner.resolveEffectiveAccelerator(
      requestedAccelerator = accelerator,
      modelAccelerators = model.accelerators,
      gpuAccessible = gpuAccessible,
      isTensorG4OrNewer = isTensorG4Plus,
      hasTensorNpuDispatchLib = hasTensorNpuDispatch,
      isPixelDevice = isPixelDevice(),
    )

    if (effectiveAccelerator != accelerator) {
      val reason = if (accelerator == Accelerator.NPU.label || accelerator == Accelerator.TPU.label) {
        "NPU/TPU unavailable on this device (tensorG4+=$isTensorG4Plus, dispatchLib=$hasTensorNpuDispatch)"
      } else {
        "GPU unavailable (OpenCL not accessible)"
      }
      Log.w(TAG, "$reason — using $effectiveAccelerator")
      RequestLogStore.addEvent(
        "$reason, using $effectiveAccelerator",
        level = LogLevel.WARNING,
        modelName = model.name,
        category = EventCategory.MODEL,
      )
    }

    val effectiveVisionAccelerator = if (visionAccelerator == Accelerator.GPU.label && !gpuAccessible) {
      Accelerator.CPU.label
    } else if (
      (visionAccelerator == Accelerator.NPU.label || visionAccelerator == Accelerator.TPU.label) &&
      isPixelDevice() &&
      !(isTensorG4Plus && hasTensorNpuDispatch)
    ) {
      if (gpuAccessible) Accelerator.GPU.label else Accelerator.CPU.label
    } else {
      visionAccelerator
    }

    val cpuThreadCount = CpuTopology.effectiveCpuThreadCount(
      thermalThrottled = ServerMetrics.thermalThrottled.value,
    )
    val visionBackend = when (effectiveVisionAccelerator) {
      Accelerator.CPU.label -> Backend.CPU(threadCount = cpuThreadCount)
      Accelerator.GPU.label -> Backend.GPU()
      Accelerator.NPU.label,
      Accelerator.TPU.label -> Backend.NPU(nativeLibraryDir = context.applicationInfo.nativeLibraryDir)
      else -> Backend.GPU()
    }

    val preferredBackend = when (effectiveAccelerator) {
      Accelerator.CPU.label -> Backend.CPU(threadCount = cpuThreadCount)
      Accelerator.GPU.label -> Backend.GPU()
      Accelerator.NPU.label,
      Accelerator.TPU.label -> Backend.NPU(nativeLibraryDir = context.applicationInfo.nativeLibraryDir)
      else -> Backend.CPU(threadCount = cpuThreadCount)
    }

    return BackendResolution(
      preferredBackend = preferredBackend,
      visionBackend = visionBackend,
      effectiveAccelerator = effectiveAccelerator,
      canFallbackToCpu = canFallbackToCpu,
    )
  }

  @OptIn(ExperimentalApi::class)
  fun createAndInitEngine(
    context: Context,
    model: Model,
    supportImage: Boolean,
    supportAudio: Boolean,
    configOverrides: Map<String, Any>?,
    systemInstruction: Contents?,
    tools: List<ToolProvider>,
    initialMessages: List<Message>,
    enableConversationConstrainedDecoding: Boolean,
    onDone: (String) -> Unit,
  ) {
    val validationError = validateModelFileAndStorage(context, model, configOverrides)
    if (validationError != null) {
      onDone(validationError)
      return
    }

    val deviceProfile = DeviceHardwareProfile.detectCurrentProfile(context)
    ServerMetrics.setDeviceTier(deviceProfile.tier.label)
    val maxTokens = configOverrides?.let {
      (it[ConfigKeys.MAX_TOKENS.id] as? Number)?.toInt() ?: DEFAULT_MAX_TOKEN
    } ?: run {
      val configured = model.getIntConfigValue(key = ConfigKeys.MAX_TOKENS, defaultValue = DEFAULT_MAX_TOKEN)
      val tierMax = deviceProfile.maxDefaultContextTokens
      if (deviceProfile.tier == com.ollitert.llm.server.common.DeviceTier.LOW_RAM && tierMax != null) {
        configured.coerceAtMost(tierMax)
      } else {
        configured
      }
    }
    val topK = configOverrides?.let {
      (it[ConfigKeys.TOPK.id] as? Number)?.toInt() ?: DEFAULT_TOPK
    } ?: model.getIntConfigValue(key = ConfigKeys.TOPK, defaultValue = DEFAULT_TOPK)
    val topP = configOverrides?.let {
      (it[ConfigKeys.TOPP.id] as? Number)?.toFloat() ?: DEFAULT_TOPP
    } ?: model.getFloatConfigValue(key = ConfigKeys.TOPP, defaultValue = DEFAULT_TOPP)
    val temperature = configOverrides?.let {
      (it[ConfigKeys.TEMPERATURE.id] as? Number)?.toFloat() ?: DEFAULT_TEMPERATURE
    } ?: model.getFloatConfigValue(key = ConfigKeys.TEMPERATURE, defaultValue = DEFAULT_TEMPERATURE)
    val seed = configOverrides.samplerSeedOrRandom()

    val backendResolution = resolveBackends(context, model, configOverrides)
    val preferredBackend = backendResolution.preferredBackend
    val visionBackend = backendResolution.visionBackend
    val canFallbackToCpu = backendResolution.canFallbackToCpu
    val canFallbackToGpu = model.accelerators.contains(Accelerator.GPU)
    val gpuAccessible = GpuAvailability.isOpenClAccessible
    val enableFloat16Gpu = DeviceHardwareProfile.currentDeviceSupportsFloat16Gpu(
      GpuAvailability.loadedLibraryName,
    )
    val modelPath = model.getPath(context = context)
    val persistentCacheDir = LiteRtCacheManager.resolveAndPrepareCacheDir(context, model)?.absolutePath
      ?: if (modelPath.startsWith("/data/local/tmp")) {
        context.getExternalFilesDir(null)?.absolutePath
      } else {
        null
      }

    val cpuThreadCount = CpuTopology.effectiveCpuThreadCount(
      thermalThrottled = ServerMetrics.thermalThrottled.value,
    )

    fun toSdkBackend(kind: BackendKind, stepCpuThreadCount: Int?): Backend = when (kind) {
      BackendKind.NPU -> Backend.NPU(nativeLibraryDir = context.applicationInfo.nativeLibraryDir)
      BackendKind.GPU -> Backend.GPU()
      BackendKind.CPU -> Backend.CPU(threadCount = stepCpuThreadCount ?: cpuThreadCount)
    }

    fun toBackendKind(backend: Backend): BackendKind = when (backend) {
      is Backend.NPU,
      is Backend.GOOGLE_TENSOR -> BackendKind.NPU
      is Backend.GPU -> BackendKind.GPU
      else -> BackendKind.CPU
    }

    fun engineConfigFor(step: BackendPlanStep): EngineConfig {
      val backend = toSdkBackend(step.backend, step.cpuThreadCount)
      val vision = toSdkBackend(step.visionBackend, step.cpuThreadCount)
      val activationDataType = if (step.activationPrecision == ActivationPrecision.FLOAT16) {
        ActivationDataType.FLOAT16
      } else {
        null
      }
      return EngineConfig(
        modelPath = modelPath,
        backend = backend,
        visionBackend = if (supportImage) vision else null,
        // GPU audio acceleration is opt-in (Settings → Model Behaviour): the
        // executor may be unsupported on some devices, so CPU stays the default.
        audioBackend = when {
          !supportAudio -> null
          ServerPrefs.isAudioGpuAccelerationEnabled(context) -> Backend.GPU()
          else -> Backend.CPU(threadCount = cpuThreadCount)
        },
        maxNumTokens = maxTokens,
        activationDataType = activationDataType,
        speculativeDecodingConfig = speculativeDecodingConfig(step.speculativeDecoding),
        cacheDir = persistentCacheDir,
      )
    }

    val supportsSpeculativeDecoding = try {
      ModelInfo.from(modelPath).use { modelInfo ->
        (modelInfo as? ModelInfo.Llm)?.hasSpeculativeDecodingSupport() == true
      }
    } catch (e: Exception) {
      Log.w(TAG, "Capabilities probe failed for '${model.name}': ${e.message}")
      false
    }

    val specDecUserEnabled = configOverrides?.configSpeculativeDecodingEnabled()
      ?: model.configValues.configSpeculativeDecodingEnabled()
      ?: deviceProfile.defaultSpeculativeDecoding
    val enableSpeculativeDecoding = supportsSpeculativeDecoding &&
      ModelCapability.SPECULATIVE_DECODING in model.capabilities &&
      specDecUserEnabled

    val plan = BackendFallbackPlanner.buildBackendFallbackPlan(
      preferredBackend = toBackendKind(preferredBackend),
      visionBackend = toBackendKind(visionBackend),
      gpuAccessible = gpuAccessible,
      canFallbackToGpu = canFallbackToGpu,
      canFallbackToCpu = canFallbackToCpu,
      enableFloat16Gpu = enableFloat16Gpu,
      enableSpeculativeDecoding = enableSpeculativeDecoding,
      cpuThreadCount = cpuThreadCount,
    )

    var lastError: Exception? = null
    for ((index, step) in plan.withIndex()) {
      val isFallback = index > 0
      if (isFallback && step.backend == BackendKind.CPU) {
        ServerMetrics.onCpuFallbackStarted()
      }
      val precisionLabel = step.activationPrecision.label
      try {
        val instance = initEngineWithConversation(
          engineConfig = engineConfigFor(step),
          enableConversationConstrainedDecoding = enableConversationConstrainedDecoding,
          topK = topK,
          topP = topP,
          temperature = temperature,
          seed = seed,
          systemInstruction = systemInstruction,
          tools = tools,
          initialMessages = initialMessages,
          effectiveBackendLabel = step.backend.label,
          activationDataTypeLabel = precisionLabel,
          speculativeDecodingEnabled = step.speculativeDecoding,
          cpuThreadCount = step.cpuThreadCount,
        )
        model.instance = instance
        if (persistentCacheDir != null) {
          LiteRtCacheManager.enforceCacheBudget(context, model)
        }
        val suffix = buildString {
          if (precisionLabel != ActivationPrecision.DEFAULT.label) append(" $precisionLabel")
          if (step.speculativeDecoding) append(" MTP")
          if (step.cpuThreadCount != null) append(" threads=${step.cpuThreadCount}")
        }
        Log.i(TAG, "Engine initialized successfully on ${step.backend.label}$suffix for '${model.name}'" +
          if (isFallback) " (fallback)" else "")
        RequestLogStore.addEvent(
          "Engine initialized on ${step.backend.label}$suffix" +
            if (isFallback) " (fallback)" else "",
          level = LogLevel.INFO,
          modelName = model.name,
          category = EventCategory.MODEL,
        )
        onDone("")
        return
      } catch (e: Exception) {
        lastError = e
        val nextStep = plan.getOrNull(index + 1)
        Log.e(TAG, "Engine init failed for '${model.name}' on ${step.backend.label}($precisionLabel): " +
          "[${e::class.simpleName}] ${e.message}", e)
        if (nextStep != null) {
          Log.w(TAG, "Retrying '${model.name}' with ${nextStep.backend.label}(${nextStep.activationPrecision.label})")
          RequestLogStore.addEvent(
            "${step.backend.label}($precisionLabel) init failed, retrying ${nextStep.backend.label}(${nextStep.activationPrecision.label}): " +
              e.message?.take(LOG_ERROR_PREVIEW_SHORT_CHARS),
            level = LogLevel.WARNING,
            modelName = model.name,
            category = EventCategory.MODEL,
          )
        } else {
          RequestLogStore.addEvent(
            "${step.backend.label}($precisionLabel) init failed: [${e::class.simpleName}] ${e.message?.take(LOG_ERROR_PREVIEW_LONG_CHARS)}",
            level = LogLevel.ERROR,
            modelName = model.name,
            category = EventCategory.MODEL,
          )
        }
      }
    }

    onDone(cleanUpLiteRtErrorMessage(lastError?.message ?: context.getString(R.string.error_unknown)))
  }

  /**
   * Builds an [Engine] from [engineConfig], initializes it, and creates the initial
   * [Conversation]. Shared by the preferred-backend path and the CPU fallback path in
   * [createAndInitEngine]; callers only decide which backend config to pass and how to
   * log/report outcomes.
   *
   * Owns resource safety for the half-constructed pair: if engine creation, initialization,
   * or conversation creation throws, the engine is closed and GC is hinted before rethrowing.
   */
  @OptIn(ExperimentalApi::class)
  private fun initEngineWithConversation(
    engineConfig: EngineConfig,
    enableConversationConstrainedDecoding: Boolean,
    topK: Int,
    topP: Float,
    temperature: Float,
    seed: Int,
    systemInstruction: Contents?,
    tools: List<ToolProvider>,
    initialMessages: List<Message>,
    effectiveBackendLabel: String = "",
    activationDataTypeLabel: String? = null,
    speculativeDecodingEnabled: Boolean = false,
    cpuThreadCount: Int? = null,
  ): LlmModelInstance = nativeFlagScope.run(
    capture = ::captureExperimentalFlags,
    restore = ::restoreExperimentalFlags,
  ) {
    var engine: Engine? = null
    try {
      val initializedEngine = Engine(engineConfig)
      engine = initializedEngine
      // Enable native benchmark collection before initialize() so LiteRT-LM populates
      // EngineSettings::BenchmarkParams and Conversation.getBenchmarkInfo() returns exact
      // prefill/decode token counts and throughput on every turn.
      ExperimentalFlags.enableBenchmark = true
      initializedEngine.initialize()
      ExperimentalFlags.enableConversationConstrainedDecoding =
        enableConversationConstrainedDecoding
      // NPU backends reject custom sampler configs, so only non-NPU gets one.
      val useSampler = engineConfig.backend !is Backend.NPU &&
        engineConfig.backend !is Backend.GOOGLE_TENSOR
      val conversation = initializedEngine.createConversation(
        ConversationConfig(
          // Flag only gates whether per-message ResponseFormat is permitted —
          // it has no effect unless a request actually passes one. Always-on
          // so json_schema requests can use native constrained decoding.
          enableResponseFormat = true,
          samplerConfig =
            if (useSampler) {
              SamplerConfig(
                topK = topK,
                topP = topP.toDouble(),
                temperature = temperature.toDouble(),
                seed = seed,
              )
            } else {
              null
            },
          systemInstruction = systemInstruction,
          tools = tools,
          initialMessages = initialMessages,
          automaticToolCalling = false,
        ),
      )
      LlmModelInstance(
        engine = initializedEngine,
        conversation = conversation,
        effectiveBackend = effectiveBackendLabel,
        activationDataType = activationDataTypeLabel,
        speculativeDecodingEnabled = speculativeDecodingEnabled,
        cpuThreadCount = cpuThreadCount,
        isConversationClean = true,
        conversationSignature = ServerLlmModelHelper.buildConversationSignature(
          topK = topK,
          topP = topP,
          temperature = temperature,
          systemInstruction = systemInstruction,
          tools = tools,
          initialMessages = initialMessages,
          constrainedDecoding = enableConversationConstrainedDecoding,
          hasExplicitSeed = false,
        ),
      )
    } catch (failure: Throwable) {
      try { engine?.close() } catch (closeEx: Exception) {
        Log.w(TAG, "Engine.close() failed during init cleanup", closeEx)
      }
      System.gc()
      throw failure
    }
  }

  @OptIn(ExperimentalApi::class)
  fun createConversation(
    engine: Engine,
    model: Model,
    systemInstruction: Contents?,
    tools: List<ToolProvider>,
    initialMessages: List<Message>,
    enableConversationConstrainedDecoding: Boolean,
  ): Conversation {
    val topK = model.getIntConfigValue(key = ConfigKeys.TOPK, defaultValue = DEFAULT_TOPK)
    val topP = model.getFloatConfigValue(key = ConfigKeys.TOPP, defaultValue = DEFAULT_TOPP)
    val temperature =
      model.getFloatConfigValue(key = ConfigKeys.TEMPERATURE, defaultValue = DEFAULT_TEMPERATURE)
    val seed = model.configValues.samplerSeedOrRandom()

    return withConversationConstrainedDecoding(enableConversationConstrainedDecoding) {
      val isNpuBackend = engine.engineConfig.backend is Backend.NPU ||
        engine.engineConfig.backend is Backend.GOOGLE_TENSOR
      engine.createConversation(
        ConversationConfig(
          // Flag only gates whether per-message ResponseFormat is permitted —
          // it has no effect unless a request actually passes one. Always-on
          // so json_schema requests can use native constrained decoding.
          enableResponseFormat = true,
          samplerConfig =
            if (!isNpuBackend) {
              SamplerConfig(
                topK = topK,
                topP = topP.toDouble(),
                temperature = temperature.toDouble(),
                seed = seed,
              )
            } else {
              null
            },
          systemInstruction = systemInstruction,
          tools = tools,
          initialMessages = initialMessages,
          automaticToolCalling = false,
        )
      )
    }
  }

  internal fun createIdleConversation(engine: Engine): Conversation =
    withConversationConstrainedDecoding(false) {
      engine.createConversation(ConversationConfig(automaticToolCalling = false))
    }

  @OptIn(ExperimentalApi::class)
  private fun withConversationConstrainedDecoding(
    enabled: Boolean,
    create: () -> Conversation,
  ): Conversation = nativeFlagScope.run(
    capture = ::captureExperimentalFlags,
    restore = ::restoreExperimentalFlags,
  ) {
    ExperimentalFlags.enableConversationConstrainedDecoding = enabled
    create()
  }
}
