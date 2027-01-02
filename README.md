# Awesome local LLM <img src="https://awesome.re/badge.svg"/>
A curated list of awesome platforms, tools, practices and resources that helps run LLMs locally

## Table of Contents

- [Inference platforms](#inference-platforms)
- [Inference engines](#inference-engines)
- [User Interfaces](#user-interfaces)
- [Large Language Models](#large-language-models)
  - [Explorers, Benchmarks, Leaderboards](#explorers-benchmarks-leaderboards)
  - [Model providers](#model-providers)
  - [Specific models](#specific-models)
    - [General purpose](#general-purpose)
    - [Coding](#coding)
    - [Decision](#decision)
    - [Multimodal](#multimodal)
    - [Image](#image)
    - [Audio](#audio)
    - [Retrieval-Augmented Generation](#retrieval-augmented-generation)
    - [Safeguards](#safeguards)
    - [Miscellaneous](#miscellaneous)
- [Tools](#tools)
  - [Models](#models)
  - [Agent Frameworks](#agent-frameworks)
  - [Model Context Protocol](#model-context-protocol)
  - [Retrieval-Augmented Generation](#retrieval-augmented-generation-1)
  - [Coding Agents](#coding-agents)
  - [Computer Use](#computer-use)
  - [Browser Automation](#browser-automation)
  - [Memory Management](#memory-management)
  - [Testing, Evaluation and Observability](#testing-evaluation-and-observability)
  - [Research](#research)
  - [Training and Fine-tuning](#training-and-fine-tuning)
  - [Security and Sandboxing](#security-and-sandboxing)
  - [Miscellaneous](#miscellaneous-1)
- [Hardware](#hardware)
- [Tutorials](#tutorials)
  - [Models](#models-1)
  - [Prompt Engineering](#prompt-engineering)
  - [Context Engineering](#context-engineering)
  - [Inference](#inference)
  - [Agents](#agents)
  - [Retrieval-Augmented Generation](#retrieval-augmented-generation-2)
  - [Miscellaneous](#miscellaneous-2)
- [Communities](#communities)

## Inference platforms

- [LM Studio](https://lmstudio.ai/) - discover, download and run local LLMs
- <img src="https://img.shields.io/github/stars/unslothai/unsloth?style=social" height="17" align="absmiddle"/> [unsloth](https://github.com/unslothai/unsloth) - run and train LLMs and diffusion models locally
- <img src="https://img.shields.io/github/stars/mudler/LocalAI?style=social" height="17" align="absmiddle"/> [LocalAI](https://github.com/mudler/LocalAI) -  the free, open-source alternative to OpenAI, Claude and others
- <img src="https://img.shields.io/github/stars/menloresearch/jan?style=social" height="17" align="absmiddle"/> [jan](https://github.com/menloresearch/jan) - an open source alternative to ChatGPT that runs 100% offline on your computer
- <img src="https://img.shields.io/github/stars/ChatBoxAI/ChatBox?style=social" height="17" align="absmiddle"/> [ChatBox](https://github.com/ChatBoxAI/ChatBox) - user-friendly desktop client app for AI models/LLMs
- <img src="https://img.shields.io/github/stars/lemonade-sdk/lemonade?style=social" height="17" align="absmiddle"/> [lemonade](https://github.com/lemonade-sdk/lemonade) - a local LLM server with GPU and NPU Acceleration

[Back to Table of Contents](#table-of-contents)

## Inference engines

- <img src="https://img.shields.io/github/stars/ollama/ollama?style=social" height="17" align="absmiddle"/> [ollama](https://github.com/ollama/ollama) - get up and running with LLMs
- <img src="https://img.shields.io/github/stars/ggml-org/llama.cpp?style=social" height="17" align="absmiddle"/> [llama.cpp](https://github.com/ggml-org/llama.cpp) - LLM inference in C/C++
- <img src="https://img.shields.io/github/stars/vllm-project/vllm?style=social" height="17" align="absmiddle"/> [vllm](https://github.com/vllm-project/vllm) - a high-throughput and memory-efficient inference and serving engine for LLMs
- <img src="https://img.shields.io/github/stars/exo-explore/exo?style=social" height="17" align="absmiddle"/> [exo](https://github.com/exo-explore/exo) - run your own AI cluster at home with everyday devices
- <img src="https://img.shields.io/github/stars/microsoft/BitNet?style=social" height="17" align="absmiddle"/> [BitNet](https://github.com/microsoft/BitNet) - official inference framework for 1-bit LLMs
- <img src="https://img.shields.io/github/stars/Niko1221/Strata?style=social" height="17" align="absmiddle"/> [Strata](https://github.com/Niko1221/Strata) - inference engine for running big AI models on any consumer hardware
- <img src="https://img.shields.io/github/stars/sgl-project/sglang?style=social" height="17" align="absmiddle"/> [sglang](https://github.com/sgl-project/sglang) - a fast serving framework for large language models and vision language models
- <img src="https://img.shields.io/github/stars/jundot/omlx?style=social" height="17" align="absmiddle"/> [omlx](https://github.com/jundot/omlx) - LLM inference server with continuous batching & SSD caching for Apple Silicon — managed from the macOS menu bar
- <img src="https://img.shields.io/github/stars/GeeeekExplorer/nano-vllm?style=social" height="17" align="absmiddle"/> [Nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm) - a lightweight vLLM implementation built from scratch
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/NVIDIA/TensorRT-LLM?style=social" height="17" align="absmiddle"/> [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) - provides users with an easy-to-use Python API to define Large Language Models (LLMs) and supports state-of-the-art optimizations to perform inference efficiently on NVIDIA GPUs
- <img src="https://img.shields.io/github/stars/LostRuins/koboldcpp?style=social" height="17" align="absmiddle"/> [koboldcpp](https://github.com/LostRuins/koboldcpp) - run GGUF models easily with a KoboldAI UI
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/ai-dynamo/dynamo?style=social" height="17" align="absmiddle"/> [dynamo](https://github.com/ai-dynamo/dynamo) - a datacenter scale distributed inference serving framework
- <img src="https://img.shields.io/github/stars/EricLBuehler/mistral.rs?style=social" height="17" align="absmiddle"/> [mistral.rs](https://github.com/EricLBuehler/mistral.rs) - fast, flexible LLM inference
- <img src="https://img.shields.io/github/stars/magnitudedev/magnitude?style=social" height="17" align="absmiddle"/> [magnitude](https://github.com/magnitudedev/magnitude) - open source inference engine that spreads models across your GPU, RAM, and SSD
- <img src="https://img.shields.io/github/stars/ml-explore/mlx-lm?style=social" height="17" align="absmiddle"/> [mlx-lm](https://github.com/ml-explore/mlx-lm) - generate text and fine-tune large language models on Apple silicon with MLX
- <img src="https://img.shields.io/github/stars/flashinfer-ai/flashinfer?style=social" height="17" align="absmiddle"/> [flashinfer](https://github.com/flashinfer-ai/flashinfer) - kernel library for LLM serving
- <img src="https://img.shields.io/badge/Google-%234285F4?logo=google&logoColor=red" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/google-ai-edge/LiteRT-LM?style=social" height="17" align="absmiddle"/> [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) - Google's production-ready, high-performance, open-source inference framework for deploying Large Language Models on edge devices
- <img src="https://img.shields.io/github/stars/gpustack/gpustack?style=social" height="17" align="absmiddle"/> [gpustack](https://github.com/gpustack/gpustack) - simple, scalable AI model deployment on GPU clusters
- <img src="https://img.shields.io/github/stars/Blaizzy/mlx-vlm?style=social" height="17" align="absmiddle"/> [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) - a package for inference and fine-tuning of Vision Language Models (VLMs) on your Mac using MLX
- <img src="https://img.shields.io/github/stars/sgl-project/mini-sglang?style=social" height="17" align="absmiddle"/> [mini-sglang](https://github.com/sgl-project/mini-sglang) - a lightweight yet high-performance inference framework for Large Language Models
- <img src="https://img.shields.io/github/stars/pytorch/executorch?style=social" height="17" align="absmiddle"/> [executorch](https://github.com/pytorch/executorch) - on-device AI across mobile, embedded and edge for PyTorch
- <img src="https://img.shields.io/badge/Google-%234285F4?logo=google&logoColor=red" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/google-ai-edge/litert?style=social" height="17" align="absmiddle"/> [LiteRT](https://github.com/google-ai-edge/litert) - Google's on-device framework for high-performance ML & GenAI deployment on edge platforms, via efficient conversion, runtime, and optimization
- <img src="https://img.shields.io/github/stars/b4rtaz/distributed-llama?style=social" height="17" align="absmiddle"/> [distributed-llama](https://github.com/b4rtaz/distributed-llama) - connect home devices into a powerful cluster to accelerate LLM inference
- <img src="https://img.shields.io/github/stars/ikawrakow/ik_llama.cpp?style=social" height="17" align="absmiddle"/> [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) - llama.cpp fork with additional SOTA quants and improved performance
- <img src="https://img.shields.io/github/stars/lightseekorg/tokenspeed?style=social" height="17" align="absmiddle"/> [tokenspeed](https://github.com/lightseekorg/tokenspeed) - a speed-of-light LLM inference engine
- <img src="https://img.shields.io/github/stars/dphnAI/sonar?style=social" height="17" align="absmiddle"/> [sonar](https://github.com/dphnAI/sonar) - large-scale LLM inference engine based on vLLM
- <img src="https://img.shields.io/github/stars/FastFlowLM/FastFlowLM?style=social" height="17" align="absmiddle"/> [FastFlowLM](https://github.com/FastFlowLM/FastFlowLM) - run LLMs on AMD Ryzen™ AI NPUs
- <img src="https://img.shields.io/github/stars/brontoguana/krasis?style=social" height="17" align="absmiddle"/> [krasis](https://github.com/brontoguana/krasis) - a Hybrid LLM runtime which focuses on efficient running of larger models on consumer grade VRAM limited hardware
- <img src="https://img.shields.io/github/stars/intel/llm-scaler?style=social" height="17" align="absmiddle"/> [llm-scaler](https://github.com/intel/llm-scaler) - run LLMs on Intel Arc™ Pro B60 and B70 GPUs
- <img src="https://img.shields.io/github/stars/nlzy/vllm-gfx906?style=social" height="17" align="absmiddle"/> [vllm-gfx906](https://github.com/nlzy/vllm-gfx906) - vLLM for AMD gfx906 GPUs, e.g. Radeon VII / MI50 / MI60

[Back to Table of Contents](#table-of-contents)

## User Interfaces

- <img src="https://img.shields.io/github/stars/open-webui/open-webui?style=social" height="17" align="absmiddle"/> [Open WebUI](https://github.com/open-webui/open-webui) - User-friendly AI Interface (Supports Ollama, OpenAI API, ...)
- <img src="https://img.shields.io/github/stars/oobabooga/textgen?style=social" height="17" align="absmiddle"/> [TextGen](https://github.com/oobabooga/textgen) - open-source, private desktop app for local LLMs with text, vision, tool-calling, and OpenAI/Anthropic-compatible API
- <img src="https://img.shields.io/github/stars/SillyTavern/SillyTavern?style=social" height="17" align="absmiddle"/> [SillyTavern](https://github.com/SillyTavern/SillyTavern) - LLM Frontend for Power Users
- <img src="https://img.shields.io/github/stars/n4ze3m/page-assist?style=social" height="17" align="absmiddle"/> [Page Assist](https://github.com/n4ze3m/page-assist) - Use your locally running AI models to assist you in your web browsing

[Back to Table of Contents](#table-of-contents)

## Large Language Models

### Explorers, Benchmarks, Leaderboards

- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) - leaderboard comparing quants and fine-tunes of open models on agentic benchmarks against memory, time and cost
- [Arena](https://arena.ai/) - benchmark & compare the best AI models
- [AI Models & API Providers Analysis](https://artificialanalysis.ai/) - understand the AI landscape to choose the best model and provider for your use case
- [SWE-rebench](https://swe-rebench.com/) - a continuously evolving and decontaminated benchmark for software engineering LLMs
- <img src="https://img.shields.io/github/stars/petergpt/bullshit-benchmark?style=social" height="17" align="absmiddle"/> [BullshitBench](https://github.com/petergpt/bullshit-benchmark) - measure whether AI models challenge nonsensical prompts instead of confidently answering them
- [LLM Explorer](https://llm-explorer.com/) - explore list of the open-source LLM models
- [Dubesor LLM Benchmark table](https://dubesor.de/benchtable) - small-scale manual performance comparison benchmark
- [oobabooga benchmark](https://oobabooga.github.io/benchmark.html) - a list sorted by size (on disk) for each score
- [CyberGym](https://www.cybergym.io/) - evaluating AI agents' real-world cybersecurity capabilities at scale
- <img src="https://img.shields.io/github/stars/IBM/vakra?style=social" height="17" align="absmiddle"/> [vakra](https://github.com/IBM/vakra) -  a benchmark for evaluating multi-hop, multi-source tool-calling in AI agents
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/NVIDIA/swe-serve?style=social" height="17" align="absmiddle"/> [swe-serve](https://github.com/NVIDIA/swe-serve) - an agentic benchmark of 53 production inference-engineering tasks derived from merged SGLang pull requests, run with Harbor

[Back to Table of Contents](#table-of-contents)

### Model providers

- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Qwen](https://huggingface.co/Qwen) - powered by Alibaba Cloud
- <img src="https://img.shields.io/badge/Mistral%20AI-%23FA520F?logo=mistralai&logoColor=%23FFFFFF" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Mistral AI](https://huggingface.co/mistralai) - a pioneering French artificial intelligence startup
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Tencent](https://huggingface.co/tencent) - a profile of a Chinese multinational technology conglomerate and holding company
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Unsloth AI](https://huggingface.co/unsloth) - focusing on making AI more accessible to everyone (GGUFs etc.)
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [bartowski](https://huggingface.co/bartowski) - providing GGUF versions of popular LLMs
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Beijing Academy of Artificial Intelligence](https://huggingface.co/BAAI) - a private non-profit organization engaged in AI research and development
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Open Thoughts](https://huggingface.co/open-thoughts) - a team of researchers and engineers curating the best open reasoning datasets

[Back to Table of Contents](#table-of-contents)

### Specific models

#### General purpose

- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [DeepSeek-V4](https://huggingface.co/collections/deepseek-ai/deepseek-v4) - a collection of the DeepSeek V4 LLMs
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Qwen4](https://huggingface.co/collections/Qwen/qwen4) - a collection of the latest generation Qwen LLMs
- <img src="https://img.shields.io/badge/Mistral%20AI-%23FA520F?logo=mistralai&logoColor=%23FFFFFF" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Mistral Models](https://huggingface.co/collections/mistralai/mistral-models) - Mistral's flagship open-weight models — built for breadth: frontier-grade reasoning, multimodal input, code generation, and agentic capabilities
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Inkling 2](https://huggingface.co/collections/thinkingmachines/inkling-2) - a collection of general-purpose multimodal models designed to be used by developers building AI-powered applications, including agentic and tool-use systems, coding assistants, chatbots, and retrieval-augmented generation systems
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [NVIDIA Nemotron v3](https://huggingface.co/collections/nvidia/nvidia-nemotron-v3) - a family of open models from NVIDIA with open weights, training data and recipes, delivering leading efficiency and accuracy for building specialized AI agents
- <img src="https://img.shields.io/badge/Google-%234285F4?logo=google&logoColor=red" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Gemma 4](https://huggingface.co/collections/google/gemma-4) - a family of open models built by Google DeepMind, that are multimodal, handling text and image input (with audio supported on small models) and generating text output
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Muse Glimmer 1.5](https://huggingface.co/collections/meta-models/muse-glimmer-15) - a 30-billion-parameter causal language model from Meta with a dedicated perception encoder, designed for agentic workflows and coding
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Amazon-Ergo](https://huggingface.co/collections/Amazon-FMR/amazon-ergo) - a frontier open-weights model from Amazon for software engineering and agentic workflows
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Hunyuan](https://huggingface.co/collections/tencent/hunyuan-dense-model-6890632cda26b19119c9c5e7) - a collection of Tencent's open-source efficient LLMs designed for versatile deployment across diverse computational environments
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Phi-4](https://huggingface.co/collections/microsoft/phi-4) - a family of small language, multi-modal and reasoning models from Microsoft
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Kimi K3](https://huggingface.co/collections/moonshotai/kimi-k3) - a collection of open-source, native multimodal agentic models from Moonshot AI
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [GLM-5.4](https://huggingface.co/collections/zai-org/glm-54) - a Z.ai's first flagship model built on the Loop Transformer architecture, reaching intelligence levels comparable to 2T-3T parameter models
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Ling-3.1-flash](https://huggingface.co/inclusionAI/Ling-3.1-flash) - an upgraded native hybrid reasoning model from inclusionAI designed for complex, real-world tasks
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Granite 4.1](https://huggingface.co/collections/ibm-granite/granite-41-language-models) - efficient language models from IBM for multilingual generation, coding, RAG, and AI assistant workflows
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Ornith-1.5](https://huggingface.co/collections/ornith-ai/ornith-15) - a collection of open-source models for agentic tasks and coding
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [MiniCPM5](https://huggingface.co/collections/openbmb/minicpm5) - a collection of SOTA on-device LLMs, small yet powerful
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [LFM3](https://huggingface.co/collections/LiquidAI/lfm3) - a family of models from LiquidAI designed for specialized on-device intelligence

[Back to Table of Contents](#table-of-contents)

#### Coding

- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Ripple-65B-Preview](https://huggingface.co/ricursiveAI/Ripple-65B-Preview) - an U.S. open-weight SOTA model on agentic coding
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Qwen3-Coder-Next](https://huggingface.co/collections/Qwen/qwen3-coder-next) - a collection of Qwen's open-weight language models designed specifically for coding agents and local development
- <img src="https://img.shields.io/badge/Mistral%20AI-%23FA520F?logo=mistralai&logoColor=%23FFFFFF" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Devstral 2](https://huggingface.co/collections/mistralai/devstral-2) - a couple of agentic LLMs for software engineering tasks, excelling at using tools to explore codebases, edit multiple files, and power SWE Agents
- <img src="https://img.shields.io/badge/Mistral%20AI-%23FA520F?logo=mistralai&logoColor=%23FFFFFF" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Mellum 2.1](https://huggingface.co/collections/JetBrains/mellum21) - an assistant model trained by JetBrain
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3) - a native multimodal model with 1M context
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [MiniMax-M2](https://huggingface.co/collections/MiniMaxAI/minimax-m2) - a collection of SOTA models for real-world dev & agents
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Flint](https://huggingface.co/RecursiveSI/flint) - a mixture-of-experts language model for coding agents
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Laguna-S-2.1](https://huggingface.co/poolside/Laguna-S-2.1) - a 118B total parameter Mixture-of-Experts model with 8B activated parameters per token, designed for agentic coding and long-horizon work
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [SWE-FastContext](https://huggingface.co/collections/microsoft/swe-fastcontext) - a family of code-search models from Microsoft powering the Explore subagent for coding agents
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [AesCode-32B](https://huggingface.co/microsoft/AesCode-32B) & [AesCode-8B](https://huggingface.co/microsoft/AesCode-8B) - models from Microsoft that generates information-rich visual artifacts such as slides, posters, and dashboards as HTML/CSS
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [MusaCoder-27B](https://huggingface.co/MooreThreads/MusaCoder-27B) - a code model developed by Moore Threads for PyTorch-to-CUDA/MUSA native kernel generation

[Back to Table of Contents](#table-of-contents)

#### Decision

- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [basal-2.0](https://huggingface.co/collections/Remek/basal-20) - a family of typed-decision models for Polish and English
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Decision 3.0](https://huggingface.co/collections/vllm-sr/decision-30) - a collection of Open multimodal foundation decision models
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [GLiNER2.5](https://huggingface.co/collections/fastino/gliner25-models) - a collection of models for schema-driven information extraction and classification
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [clef](https://huggingface.co/Cloudflare/clef) - a multimodal model from Cloudflare that turns a state and a schema of typed questions into decisions
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [d1-3B](https://huggingface.co/LiquidAI/d1-3B) & [d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M) - open source decision models

[Back to Table of Contents](#table-of-contents)

#### Multimodal

- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Qwen3-Omni](https://huggingface.co/collections/Qwen/qwen3-omni-68d100a86cd0906843ceccbe) - a collection of the natively end-to-end multilingual omni-modal foundation models from Qwen
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [GLM-4.6V](https://huggingface.co/collections/zai-org/glm-46v) - a collection of open source multimodal models with native tool use from Zhipu AI
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [MiniCPM-o & MiniCPM-V](https://huggingface.co/collections/openbmb/minicpm-o-and-minicpm-v) - multimodal models with leading performance

[Back to Table of Contents](#table-of-contents)

#### Image

- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) - a unified text-to-image generation and image editing model in the Qwen family
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Qwen3-VL](https://huggingface.co/collections/Qwen/qwen3-vl-68d2a7c1b8a8afce4ebd2dbe) - a collection of the most powerful vision-language models in the Qwen series to date
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [GLM-Image](https://huggingface.co/zai-org/GLM-Image) - an image generation model
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Ming-Image-0.1-Design](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design) - a 6B text-to-image model for UI, infographics, posters, and other text-rich visual designs
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Granite Vision](https://huggingface.co/collections/ibm-granite/granite-vision) - multimodal models from IBM built for visual document analysis and image understanding
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [HunyuanImage](https://huggingface.co/collections/tencent/hunyuanimage) - a collection of image generation models from Tencent
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [HunyuanVideo](https://huggingface.co/collections/tencent/hunyuanvideo) - a collection of video generation models from Tencent
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Youtu-Parsing-Omni](https://huggingface.co/tencent/Youtu-Parsing-Omni) - a model from Tencent that parses documents, images, charts, geometry, audio and video into structured JSON
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Vidi](https://huggingface.co/collections/bytedance-research/vidi) - a collection of models for multimodal video understanding and creation
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [FastVLM](https://huggingface.co/collections/apple/fastvlm-68ac97b9cd5cacefdd04872e) - a collection of VLMs with efficient vision encoding from Apple
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [MiniCPM-V 4.7](https://huggingface.co/collections/openbmb/minicpm-v-47) - a collection of models with single-image, multi-image, and video understanding capabilities

[Back to Table of Contents](#table-of-contents)

#### Audio

- <img src="https://img.shields.io/badge/OpenAI-%23412991?logo=openai" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) - a state-of-the-art model for automatic speech recognition (ASR) and speech translation from OpenAI
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Nemotron Speech](https://huggingface.co/collections/nvidia/nemotron-speech) - a collection of open, state-of-the-art, production‑ready enterprise speech models from NVIDIA for ASR, TTS, Speaker Diarization and S2SOpenAI
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [NVIDIA NemotronLabs VoiceChat 11B](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B) - a 11B end-to-end, real-time speech full duplex (FD) model from NVIDIA for conversational AI that jointly performs streaming speech understanding and speech generation
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Qwen3-ASR](https://huggingface.co/collections/Qwen/qwen3-asr) - a collection of models that support language identification and ASR for 52 languages and dialects
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Qwen3-TTS](https://huggingface.co/collections/Qwen/qwen3-tts) - a collection of TTS models that cover 10 major languages as well as multiple dialectal voice profiles to meet global application needs
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Granite Speech](https://huggingface.co/collections/ibm-granite/granite-speech) - a collection of compact and efficient speech-language models from IBM, specifically designed for multilingual automatic speech recognition (ASR) and bidirectional automatic speech translation (AST)
- <img src="https://img.shields.io/badge/Mistral%20AI-%23FA520F?logo=mistralai&logoColor=%23FFFFFF" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Voxtral](https://huggingface.co/collections/mistralai/voxtral) - a collection of Mistral AI Audio models
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Ming-3.0](https://huggingface.co/collections/inclusionAI/ming-30) - a collection of inclusionAI AI Audio models
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [chatterbox](https://huggingface.co/ResembleAI/chatterbox) - first production-grade open-source TTS model
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [VibeVoice](https://huggingface.co/collections/microsoft/vibevoice-68a2ef24a875c44be47b034f) - a collection of frontier text-to-speech models from Microsoft
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Kitten TTS](https://huggingface.co/KittenML/models) - a collection of open-source realistic text-to-speech models designed for lightweight deployment and high-quality voice synthesis
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Streaming Sortformer Diarizer 4spk v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) - a streaming version of a novel end-to-end neural model for speaker diarization from NVIDIA

[Back to Table of Contents](#table-of-contents)

#### Retrieval-Augmented Generation

- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Nemotron Retriever](https://huggingface.co/collections/nvidia/nemotron-retriever) - models for embedding, reranking, and document parsing for RAG and agentic retrieval
- <img src="https://img.shields.io/badge/Google-%234285F4?logo=google&logoColor=red" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) - an open multimodal embedding model built by Google DeepMind which maps text (incl. code), images, video, and audio inputs—and combinations thereof—into a single, unified 768-dimensional vector space
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Qwen3-Embedding](https://huggingface.co/collections/Qwen/qwen3-embedding) - a collection of the latest proprietary Qwen models, specifically designed for text embedding and ranking tasks
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Qwen3-VL-Embedding](https://huggingface.co/collections/Qwen/qwen3-vl-embedding) - an addition to the Qwen embedding models, specifically designed for multimodal information retrieval and cross-modal understanding
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Qwen3-Reranker](https://huggingface.co/collections/Qwen/qwen3-vl-reranker) - a collection of the latest proprietary Qwen models, engineered to refine embedding results
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Qwen3-VL-Reranker](https://huggingface.co/collections/Qwen/qwen3-vl-reranker) - an addition to the Qwen embedding models, specifically designed for multimodal information retrieval and cross-modal understanding

[Back to Table of Contents](#table-of-contents)

#### Safeguards

- <img src="https://img.shields.io/badge/Mistral%20AI-%23FA520F?logo=mistralai&logoColor=%23FFFFFF" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Shieldstral 1.0 3B](https://huggingface.co/mistralai/Shieldstral-1.0-3B) - a compact 3B-parameter, policy-adaptive multimodal safety classifier
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Granite Guardian](https://huggingface.co/collections/ibm-granite/granite-guardian) - a collection of safety models from IBM for detecting risks, toxicity, and hallucinations in LLM workflows
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Qwen3Guard](https://huggingface.co/collections/Qwen/qwen3guard-68d2729abbfae4716f3343a1) - a collection of safety moderation models built upon Qwen3
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [NemoGuard](https://huggingface.co/collections/nvidia/nemoguard) - a collection of models from NVIDIA for content safety, topic-following and security guardrails
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Nemotron-3.5-Content-Safety](https://huggingface.co/nvidia/Nemotron-3.5-Content-Safety) - a small language model (SLM) that uses Google's Gemma-3-4B-it as the base and is fine-tuned by NVIDIA on multimodal, multilingual, and reasoning-oriented content-safety datasets
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Privasis](https://huggingface.co/collections/nvidia/privasis) - a collection of lightweight text-sanitization models from NVIDIA designed to remove or abstract sensitive information from text according to a user-provided sanitization instruction
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [SingGuard](https://huggingface.co/collections/inclusionAI/singguard) - a collection of policy-adaptive multimodal LLM Guardrails with dynamic reasoning
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [HARC](https://huggingface.co/collections/microsoft/harc) - a family of safety-aligned instruction models from Microsoft trained with HARC
- <img src="https://img.shields.io/badge/OpenAI-%23412991?logo=openai" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [gpt-oss-safeguard](https://huggingface.co/collections/openai/gpt-oss-safeguard) - a collection of safety reasoning models built-upon gpt-oss from OpenAI
- <img src="https://img.shields.io/badge/OpenAI-%23412991?logo=openai" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [privacy-filter](https://huggingface.co/openai/privacy-filter) - a bidirectional token-classification model from OpenAI for personally identifiable information (PII) detection and masking in text
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [AprielGuard](https://huggingface.co/ServiceNow-AI/AprielGuard) - a safeguard model designed to detect and mitigate both safety risks and security threats in LLM interactions

[Back to Table of Contents](#table-of-contents)

#### Miscellaneous

- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Hy-Memory](https://huggingface.co/collections/tencent/hy-memory) - a compact long-term-memory writer model developed by Tencent to execute the write path inside external memory frameworks
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Hy-MT3](https://huggingface.co/collections/tencent/hy-mt3) - a multilingual translation model family developed by Tencent
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Intern-S2](https://huggingface.co/collections/internlm/intern-s2) - a collection of multimodal foundation models for scientific intelligence and long-horizon agents
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Holo4](https://huggingface.co/collections/Hcompany/holo4) - a collection of Visual Language Models for computer/mobile use, tool calls, and code
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Marco-MoE](https://huggingface.co/collections/AIDC-AI/marco-moe) - a suit of multilingual MoE models with highly-sparse architectures
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [OUI-1](https://huggingface.co/thesysdev/OUI-1) - a diffusion model built for generative UI
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Nemotron-Orchestrator-8B](https://huggingface.co/nvidia/Nemotron-Orchestrator-8B) - a state-of-the-art 8B orchestration model designed to solve complex, multi-turn agentic tasks by coordinating a diverse set of expert models and tools
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Arch-Router-1.5B](https://huggingface.co/katanemo/Arch-Router-1.5B) - the fastest LLM router model that aligns to subjective usage preferences
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Waypoint](https://huggingface.co/collections/Overworld/waypoint) - a collection of real-time interactive video world models
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Hunyuan3D](https://huggingface.co/collections/tencent/hunyuan3d) - a collection of everything related (models, datasets etc.) to 3D assets generation from Tencent
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [Hunyuan-GameCraft-1.0](https://huggingface.co/tencent/Hunyuan-GameCraft-1.0) - a novel framework for high-dynamic interactive video generation in game environments
- <img src="https://img.shields.io/badge/Hugging%20Face-black?logo=huggingface&logoColor=%23FFD21E&labelColor=black" height="17" align="absmiddle"/> [void-model](https://huggingface.co/netflix/void-model) - a model from Netflix that removes objects from videos along with all interactions they induce on the scene — not just secondary effects like shadows and reflections, but physical interactions like objects falling when a person is removed

[Back to Table of Contents](#table-of-contents)

## Tools

### Models

- <img src="https://img.shields.io/github/stars/AlexsJones/llmfit?style=social" height="17" align="absmiddle"/> [llmfit](https://github.com/AlexsJones/llmfit) - hundreds of models & providers, one command to find what runs on your hardware
- <img src="https://img.shields.io/github/stars/dottxt-ai/outlines?style=social" height="17" align="absmiddle"/> [outlines](https://github.com/dottxt-ai/outlines) - structured outputs for LLMs
- <img src="https://img.shields.io/github/stars/mostlygeek/llama-swap?style=social" height="17" align="absmiddle"/> [llama-swap](https://github.com/mostlygeek/llama-swap) - reliable model swapping for any local OpenAI compatible server - llama.cpp, vllm, etc.
- <img src="https://img.shields.io/github/stars/guidance-ai/llguidance?style=social" height="17" align="absmiddle"/> [llguidance](https://github.com/guidance-ai/llguidance) - super-fast structured outputs

[Back to Table of Contents](#table-of-contents)

### Agent Frameworks

- <img src="https://img.shields.io/github/stars/nousresearch/hermes-agent?style=social" height="17" align="absmiddle"/> [hermes-agent](https://github.com/nousresearch/hermes-agent) - the agent that grows with you
- <img src="https://img.shields.io/github/stars/Significant-Gravitas/AutoGPT?style=social" height="17" align="absmiddle"/> [AutoGPT](https://github.com/Significant-Gravitas/AutoGPT) - a powerful platform that allows you to create, deploy, and manage continuous AI agents that automate complex workflows
- <img src="https://img.shields.io/github/stars/langflow-ai/langflow?style=social" height="17" align="absmiddle"/> [langflow](https://github.com/langflow-ai/langflow) - a powerful tool for building and deploying AI-powered agents and workflows
- <img src="https://img.shields.io/github/stars/langchain-ai/langchain?style=social" height="17" align="absmiddle"/> [langchain](https://github.com/langchain-ai/langchain) - the agent engineering platform
- <img src="https://img.shields.io/github/stars/earendil-works/pi?style=social" height="17" align="absmiddle"/> [pi](https://github.com/earendil-works/pi) - AI agent toolkit: coding agent CLI, unified LLM API, TUI & web UI libraries, Slack bot, vLLM pods
- <img src="https://img.shields.io/github/stars/paperclipai/paperclip?style=social" height="17" align="absmiddle"/> [paperclip](https://github.com/paperclipai/paperclip) - the open-source app everyone uses to manage agents at work
- <img src="https://img.shields.io/github/stars/pingdotgg/t3code?style=social" height="17" align="absmiddle"/> [t3code](https://github.com/pingdotgg/t3code) - an agent harness control surface to control coding agents like Claude Code and Codex from any computer or phone
- <img src="https://img.shields.io/github/stars/lobehub/lobehub?style=social" height="17" align="absmiddle"/> [LobeHub](https://github.com/lobehub/lobehub) - open-source platform for adding autonomous super-agents to your team's chats
- <img src="https://img.shields.io/github/stars/Mintplex-Labs/anything-llm?style=social" height="17" align="absmiddle"/> [anything-llm](https://github.com/Mintplex-Labs/anything-llm) - the all-in-one Desktop & Docker AI application with built-in RAG, AI agents, No-code agent builder, MCP compatibility, and more
- <img src="https://img.shields.io/github/stars/microsoft/autogen?style=social" height="17" align="absmiddle"/> [autogen](https://github.com/microsoft/autogen) - a programming framework for agentic AI
- <img src="https://img.shields.io/github/stars/crewAIInc/crewAI?style=social" height="17" align="absmiddle"/> [crewAI](https://github.com/crewAIInc/crewAI) - a framework for orchestrating role-playing, autonomous AI agents
- <img src="https://img.shields.io/github/stars/FlowiseAI/Flowise?style=social" height="17" align="absmiddle"/> [Flowise](https://github.com/FlowiseAI/Flowise) - build AI agents, visually
- <img src="https://img.shields.io/github/stars/run-llama/llama_index?style=social" height="17" align="absmiddle"/> [llama_index](https://github.com/run-llama/llama_index) - the document processing platform for AI
- <img src="https://img.shields.io/github/stars/agno-agi/agno?style=social" height="17" align="absmiddle"/> [agno](https://github.com/agno-agi/agno) - a full-stack framework for building Multi-Agent Systems with memory, knowledge and reasoning
- <img src="https://img.shields.io/github/stars/mindsdb/mindshub?style=social" height="17" align="absmiddle"/> [mindshub](https://github.com/mindsdb/mindshub) - a unified agent workspace where open-source models complete knowledge work and software development 
- <img src="https://img.shields.io/github/stars/simstudioai/sim?style=social" height="17" align="absmiddle"/> [sim](https://github.com/simstudioai/sim) - open-source platform to build and deploy AI agent workflows
- <img src="https://img.shields.io/badge/OpenAI-%23412991?logo=openai" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/openai/openai-agents-python?style=social" height="17" align="absmiddle"/> [openai-agents-python](https://github.com/openai/openai-agents-python) - a lightweight, powerful framework for multi-agent workflows
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/NVIDIA/NemoClaw?style=social" height="17" align="absmiddle"/> [NemoClaw](https://github.com/NVIDIA/NemoClaw) - run OpenClaw more securely inside NVIDIA OpenShell with managed inference
- <img src="https://img.shields.io/github/stars/pydantic/pydantic-ai?style=social" height="17" align="absmiddle"/> [pydantic-ai](https://github.com/pydantic/pydantic-ai) - a Python agent framework designed to help you quickly, confidently, and painlessly build production grade applications and workflows with Generative AI
- <img src="https://img.shields.io/github/stars/TransformerOptimus/SuperAGI?style=social" height="17" align="absmiddle"/> [SuperAGI](https://github.com/TransformerOptimus/SuperAGI) - an open-source framework to build, manage and run useful Autonomous AI Agents
- <img src="https://img.shields.io/github/stars/camel-ai/camel?style=social" height="17" align="absmiddle"/> [camel](https://github.com/camel-ai/camel) - the first and the best multi-agent framework
- <img src="https://img.shields.io/github/stars/microsoft/agent-framework?style=social" height="17" align="absmiddle"/> [agent-framework](https://github.com/microsoft/agent-framework) - a framework for building, orchestrating and deploying AI agents and multi-agent workflows with support for Python and .NET
- <img src="https://img.shields.io/github/stars/ParadevAI/Paradev?style=social" height="17" align="absmiddle"/> [Paradev](https://github.com/ParadevAI/Paradev) - an open-source Codex App and Conductor alternative to orchestrate coding agents in parallel with your own subscriptions
- <img src="https://img.shields.io/github/stars/neuml/txtai?style=social" height="17" align="absmiddle"/> [txtai](https://github.com/neuml/txtai) - all-in-one open-source AI framework for semantic search, LLM orchestration and language model workflows
- <img src="https://img.shields.io/github/stars/katanemo/plano?style=social" height="17" align="absmiddle"/> [plano](https://github.com/katanemo/plano) - an AI-native proxy server and data plane for agentic apps handling smart LLM routing, observability, agent orchestration, and guardrails
- <img src="https://img.shields.io/badge/Google-%234285F4?logo=google&logoColor=red" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/genkit-ai/genkit?style=social" height="17" align="absmiddle"/> [genkit](https://github.com/genkit-ai/genkit) - open-source framework for building AI-powered apps in JavaScript, Go, and Python, built and used in production by Google
- <img src="https://img.shields.io/github/stars/generalaction/emdash?style=social" height="17" align="absmiddle"/> [emdash](https://github.com/generalaction/emdash) - a desktop app for running AI coding agents in parallel
- <img src="https://img.shields.io/github/stars/badboysm890/ClaraVerse?style=social" height="17" align="absmiddle"/> [ClaraVerse](https://github.com/badboysm890/ClaraVerse) - privacy-first, fully local AI workspace with Ollama LLM chat, tool calling, agent builder, Stable Diffusion, and embedded n8n-style automation
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/NVIDIA/NeMo-Agent-Toolkit?style=social" height="17" align="absmiddle"/> [NeMo-Agent-Toolkit](https://github.com/NVIDIA/NeMo-Agent-Toolkit) - an open-source library for efficiently connecting and optimizing teams of AI agents
- <img src="https://img.shields.io/github/stars/deepsense-ai/ragbits?style=social" height="17" align="absmiddle"/> [ragbits](https://github.com/deepsense-ai/ragbits) - building blocks for rapid development of GenAI applications

[Back to Table of Contents](#table-of-contents)

### Model Context Protocol

- <img src="https://img.shields.io/github/stars/microsoft/playwright-mcp?style=social" height="17" align="absmiddle"/> [playwright-mcp](https://github.com/microsoft/playwright-mcp) - Playwright MCP server
- <img src="https://img.shields.io/github/stars/github/github-mcp-server?style=social" height="17" align="absmiddle"/> [github-mcp-server](https://github.com/github/github-mcp-server) - GitHub's official MCP Server
- <img src="https://img.shields.io/github/stars/ChromeDevTools/chrome-devtools-mcp?style=social" height="17" align="absmiddle"/> [chrome-devtools-mcp](https://github.com/ChromeDevTools/chrome-devtools-mcp) - Chrome DevTools for coding agents
- <img src="https://img.shields.io/github/stars/czlonkowski/n8n-mcp?style=social" height="17" align="absmiddle"/> [n8n-mcp](https://github.com/czlonkowski/n8n-mcp) - a MCP for Claude Desktop / Claude Code / Windsurf / Cursor to build n8n workflows for you
- <img src="https://img.shields.io/github/stars/awslabs/mcp?style=social" height="17" align="absmiddle"/> [awslabs/mcp](https://github.com/awslabs/mcp) - AWS MCP Servers — helping you get the most out of AWS, wherever you use MCP
- <img src="https://img.shields.io/github/stars/sooperset/mcp-atlassian?style=social" height="17" align="absmiddle"/> [mcp-atlassian](https://github.com/sooperset/mcp-atlassian) - MCP server for Atlassian tools (Confluence, Jira)
- <img src="https://img.shields.io/github/stars/bytebase/dbhub?style=social" height="17" align="absmiddle"/> [dbhub](https://github.com/bytebase/dbhub) - zero-dependency, token-efficient database MCP server for Postgres, MySQL, SQL Server, MariaDB, SQLite

[Back to Table of Contents](#table-of-contents)

### Retrieval-Augmented Generation

- <img src="https://img.shields.io/github/stars/pathwaycom/pathway?style=social" height="17" align="absmiddle"/> [pathway](https://github.com/pathwaycom/pathway) - Python ETL framework for stream processing, real-time analytics, LLM pipelines and RAG
- <img src="https://img.shields.io/github/stars/pathwaycom/serviette?style=social" height="17" align="absmiddle"/> [serviette](https://github.com/pathwaycom/serviette) - a no-code RAG server built on Pathway that keeps answers in sync with your documents across 8 vector databases
- <img src="https://img.shields.io/github/stars/HKUDS/LightRAG?style=social" height="17" align="absmiddle"/> [LightRAG](https://github.com/HKUDS/LightRAG) - simple and fast RAG
- <img src="https://img.shields.io/github/stars/microsoft/graphrag?style=social" height="17" align="absmiddle"/> [graphrag](https://github.com/microsoft/graphrag) - a modular graph-based RAG system
- <img src="https://img.shields.io/github/stars/onyx-dot-app/onyx?style=social" height="17" align="absmiddle"/> [onyx](https://github.com/onyx-dot-app/onyx) - the AI platform connected to your company's docs, apps, and people
- <img src="https://img.shields.io/github/stars/getzep/graphiti?style=social" height="17" align="absmiddle"/> [graphiti](https://github.com/getzep/graphiti) - build real-time knowledge graphs for AI Agents
- <img src="https://img.shields.io/github/stars/deepset-ai/haystack?style=social" height="17" align="absmiddle"/> [haystack](https://github.com/deepset-ai/haystack) - AI orchestration framework to build customizable, production-ready LLM applications, best suited for building RAG, question answering, semantic search or conversational agent chatbots
- <img src="https://img.shields.io/github/stars/vanna-ai/vanna?style=social" height="17" align="absmiddle"/> [vanna](https://github.com/vanna-ai/vanna) - an open-source Python RAG framework for SQL generation and related functionality
- <img src="https://img.shields.io/github/stars/zilliztech/claude-context?style=social" height="17" align="absmiddle"/> [claude-context](https://github.com/zilliztech/claude-context) - make entire codebase the context for any coding agent
- <img src="https://img.shields.io/github/stars/pipeshub-ai/pipeshub-ai?style=social" height="17" align="absmiddle"/> [pipeshub-ai](https://github.com/pipeshub-ai/pipeshub-ai) - open-source context layer for AI agents and enterprise AI search with permission-aware search and cited answers across 30+ sources via MCP, SDKs, and built-in agents

[Back to Table of Contents](#table-of-contents)

### Coding Agents

- <img src="https://img.shields.io/github/stars/sst/opencode?style=social" height="17" align="absmiddle"/> [opencode](https://github.com/sst/opencode) - a AI coding agent built for the terminal
- <img src="https://img.shields.io/github/stars/stablyai/orca?style=social" height="17" align="absmiddle"/> [orca](https://github.com/stablyai/orca) - the AI orchestrator for 100x builders
- <img src="https://img.shields.io/github/stars/zed-industries/zed?style=social" height="17" align="absmiddle"/> [zed](https://github.com/zed-industries/zed) - a next-generation code editor designed for high-performance collaboration with humans and AI
- <img src="https://img.shields.io/github/stars/All-Hands-AI/OpenHands?style=social" height="17" align="absmiddle"/> [OpenHands](https://github.com/All-Hands-AI/OpenHands) - a platform for software development agents powered by AI
- <img src="https://img.shields.io/github/stars/cline/cline?style=social" height="17" align="absmiddle"/> [cline](https://github.com/cline/cline) - autonomous coding agent right in your IDE, capable of creating/editing files, executing commands, using the browser, and more with your permission every step of the way
- <img src="https://img.shields.io/github/stars/openinterpreter/openinterpreter?style=social" height="17" align="absmiddle"/> [openinterpreter](https://github.com/openinterpreter/openinterpreter) - a coding agent optimized for open, low-cost models like Kimi K3.1 and GLM 5.3
- <img src="https://img.shields.io/github/stars/block/goose?style=social" height="17" align="absmiddle"/> [goose](https://github.com/block/goose) - an open-source, extensible AI agent that goes beyond code suggestions
- <img src="https://img.shields.io/github/stars/herdrdev/herdr?style=social" height="17" align="absmiddle"/> [herdr](https://github.com/herdrdev/herdr) - the runtime your coding agents live on
- <img src="https://img.shields.io/github/stars/Aider-AI/aider?style=social" height="17" align="absmiddle"/> [aider](https://github.com/Aider-AI/aider) - AI pair programming in your terminal
- <img src="https://img.shields.io/github/stars/continuedev/continue?style=social" height="17" align="absmiddle"/> [continue](https://github.com/continuedev/continue) - create, share, and use custom AI code assistants with our open-source IDE extensions and hub of models, rules, prompts, docs, and other building blocks
- <img src="https://img.shields.io/github/stars/TabbyML/tabby?style=social" height="17" align="absmiddle"/> [tabby](https://github.com/TabbyML/tabby) - an open-source GitHub Copilot alternative, set up your own LLM-powered code completion server
- <img src="https://img.shields.io/github/stars/QwenLM/qwen-code?style=social" height="17" align="absmiddle"/> [qwen-code](https://github.com/QwenLM/qwen-code) - an open-source AI coding agent that lives in your terminal
- <img src="https://img.shields.io/github/stars/voideditor/void?style=social" height="17" align="absmiddle"/> [void](https://github.com/voideditor/void) - an open-source Cursor alternative, use AI agents on your codebase, checkpoint and visualize changes, and bring any model or host locally
- <img src="https://img.shields.io/github/stars/charmbracelet/crush?style=social" height="17" align="absmiddle"/> [crush](https://github.com/charmbracelet/crush) - the glamourous AI coding agent for your favourite terminal
- <img src="https://img.shields.io/github/stars/Kilo-Org/kilocode?style=social" height="17" align="absmiddle"/> [kilocode](https://github.com/Kilo-Org/kilocode) - open source AI coding assistant for planning, building, and fixing code
- <img src="https://img.shields.io/github/stars/RooCodeInc/Roo-Code?style=social" height="17" align="absmiddle"/> [Roo-Code](https://github.com/RooCodeInc/Roo-Code) - a whole dev team of AI agents in your code editor
- <img src="https://img.shields.io/github/stars/humanlayer/humanlayer?style=social" height="17" align="absmiddle"/> [humanlayer](https://github.com/humanlayer/humanlayer) - multiplayer coding agent workspace to run and steer coding agents across machines from one place
- <img src="https://img.shields.io/github/stars/openchamber/openchamber?style=social" height="17" align="absmiddle"/> [openchamber](https://github.com/openchamber/openchamber) - Agentic Development Environment based on OpenCode AI agent
- <img src="https://img.shields.io/github/stars/SWE-agent/mini-swe-agent?style=social" height="17" align="absmiddle"/> [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) - the 100 line AI agent that solves GitHub issues or helps you in your command line
- <img src="https://img.shields.io/github/stars/moonshotai/kimi-code?style=social" height="17" align="absmiddle"/> [kimi-code](https://github.com/moonshotai/kimi-code) - the starting point for next-gen agents
- <img src="https://img.shields.io/github/stars/ThePrimeagen/99?style=social" height="17" align="absmiddle"/> [99](https://github.com/ThePrimeagen/99) - neovim AI agent done right
- <img src="https://img.shields.io/github/stars/carlrobertoh/ProxyAI?style=social" height="17" align="absmiddle"/> [ProxyAI](https://github.com/carlrobertoh/ProxyAI) - the leading open-source AI copilot for JetBrains
- <img src="https://img.shields.io/github/stars/tib019/proletaria-llm?style=social" height="17" align="absmiddle"/> [ProletariaLLM](https://github.com/tib019/proletaria-llm) - a Windows app where you describe a team of coding agents in one sentence and review their work, running on your own GPU (German UI)

[Back to Table of Contents](#table-of-contents)

### Computer Use

- <img src="https://img.shields.io/github/stars/trycua/cua?style=social" height="17" align="absmiddle"/> [cua](https://github.com/trycua/cua) - the Docker Container for Computer-Use AI Agents
- <img src="https://img.shields.io/github/stars/microsoft/OmniParser?style=social" height="17" align="absmiddle"/> [OmniParser](https://github.com/microsoft/OmniParser) - a simple screen parsing tool towards pure vision based GUI agent
- <img src="https://img.shields.io/github/stars/different-ai/openwork?style=social" height="17" align="absmiddle"/> [openwork](https://github.com/different-ai/openwork) - an open-source alternative to Claude Cowork, powered by OpenCode
- <img src="https://img.shields.io/github/stars/simular-ai/Agent-S?style=social" height="17" align="absmiddle"/> [Agent-S](https://github.com/simular-ai/Agent-S) - an open agentic framework that uses computers like a human
- <img src="https://img.shields.io/github/stars/OthersideAI/self-operating-computer?style=social" height="17" align="absmiddle"/> [self-operating-computer](https://github.com/OthersideAI/self-operating-computer) - a framework to enable multimodal models to operate a computer
- <img src="https://img.shields.io/github/stars/MiniMax-AI/OpenRoom?style=social" height="17" align="absmiddle"/> [OpenRoom](https://github.com/MiniMax-AI/OpenRoom) - a browser-based desktop where AI Agent operates every app through natural language, from MiniMaxAI

[Back to Table of Contents](#table-of-contents)

### Browser Automation

- <img src="https://img.shields.io/github/stars/firecrawl/firecrawl?style=social" height="17" align="absmiddle"/> [firecrawl](https://github.com/firecrawl/firecrawl) - knowledge infrastructure that connects AI agents to the web and turns websites into LLM-ready markdown or structured data
- <img src="https://img.shields.io/github/stars/browser-use/browser-use?style=social" height="17" align="absmiddle"/> [browser-use](https://github.com/browser-use/browser-use) - make websites accessible for AI agents
- <img src="https://img.shields.io/github/stars/puppeteer/puppeteer?style=social" height="17" align="absmiddle"/> [puppeteer](https://github.com/puppeteer/puppeteer) - a JavaScript API for Chrome and Firefox
- <img src="https://img.shields.io/github/stars/microsoft/playwright?style=social" height="17" align="absmiddle"/> [playwright](https://github.com/microsoft/playwright) - a framework for Web Testing and Automation
- <img src="https://img.shields.io/github/stars/browserbase/stagehand?style=social" height="17" align="absmiddle"/> [stagehand](https://github.com/browserbase/stagehand) -  the AI Browser Automation Framework
- <img src="https://img.shields.io/github/stars/nanobrowser/nanobrowser?style=social" height="17" align="absmiddle"/> [nanobrowser](https://github.com/nanobrowser/nanobrowser) - open-source Chrome extension for AI-powered web automation
- <img src="https://img.shields.io/github/stars/Tencent/BrowserSkill?style=social" height="17" align="absmiddle"/> [BrowserSkill](https://github.com/Tencent/BrowserSkill) - CLI + extension for browser automation across any shell-capable AI agent

[Back to Table of Contents](#table-of-contents)

### Memory Management

- <img src="https://img.shields.io/github/stars/mem0ai/mem0?style=social" height="17" align="absmiddle"/> [mem0](https://github.com/mem0ai/mem0) - universal memory layer for AI Agents
- <img src="https://img.shields.io/github/stars/milla-jovovich/mempalace?style=social" height="17" align="absmiddle"/> [mempalace](https://github.com/milla-jovovich/mempalace) - the highest-scoring AI memory system ever benchmarked
- <img src="https://img.shields.io/github/stars/supermemoryai/supermemory?style=social" height="17" align="absmiddle"/> [supermemory](https://github.com/supermemoryai/supermemory) - memory engine and app that is extremely fast, scalable
- <img src="https://img.shields.io/github/stars/topoteretes/cognee?style=social" height="17" align="absmiddle"/> [cognee](https://github.com/topoteretes/cognee) - memory for AI Agents in 5 lines of code
- <img src="https://img.shields.io/github/stars/TencentCloud/tencentdb-agent-memory?style=social" height="17" align="absmiddle"/> [TencentDB-Agent-Memory](https://github.com/TencentCloud/tencentdb-agent-memory) -  a team-level memory hub for AI Agents
- <img src="https://img.shields.io/github/stars/letta-ai/letta?style=social" height="17" align="absmiddle"/> [letta](https://github.com/letta-ai/letta) - the stateful agents framework with memory, reasoning, and context management
- <img src="https://img.shields.io/github/stars/LMCache/LMCache?style=social" height="17" align="absmiddle"/> [LMCache](https://github.com/LMCache/LMCache) - supercharge your LLM with the fastest KV Cache Layer
- <img src="https://img.shields.io/github/stars/NevaMind-AI/memU?style=social" height="17" align="absmiddle"/> [memU](https://github.com/NevaMind-AI/memU) - an open-source memory framework for AI companions
- <img src="https://img.shields.io/badge/Google-%234285F4?logo=google&logoColor=red" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/google-research/reasoning-bank?style=social" height="17" align="absmiddle"/> [reasoning-bank](https://github.com/google-research/reasoning-bank) - a memory mechanism for agents that learns from both successful and failed trajectories, with reasoning stored as memory content

[Back to Table of Contents](#table-of-contents)

### Testing, Evaluation and Observability

- <img src="https://img.shields.io/github/stars/langfuse/langfuse?style=social" height="17" align="absmiddle"/> [langfuse](https://github.com/langfuse/langfuse) - an open-source LLM engineering platform: LLM Observability, metrics, evals, prompt management, playground, datasets. Integrates with OpenTelemetry, Langchain, OpenAI SDK, LiteLLM, and more
- <img src="https://img.shields.io/github/stars/comet-ml/opik?style=social" height="17" align="absmiddle"/> [opik](https://github.com/comet-ml/opik) - debug, evaluate, and monitor your LLM applications, RAG systems, and agentic workflows with comprehensive tracing, automated evaluations, and production-ready dashboards
- <img src="https://img.shields.io/github/stars/traceloop/openllmetry?style=social" height="17" align="absmiddle"/> [openllmetry](https://github.com/traceloop/openllmetry) - an open-source observability for your LLM application, based on OpenTelemetry
- <img src="https://img.shields.io/github/stars/Giskard-AI/giskard?style=social" height="17" align="absmiddle"/> [giskard](https://github.com/Giskard-AI/giskard) - an open-source evaluation & testing for AI & LLM systems
- <img src="https://img.shields.io/github/stars/Agenta-AI/agenta?style=social" height="17" align="absmiddle"/> [agenta](https://github.com/Agenta-AI/agenta) - an open-source workspace where you and your team build agents and automations
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/NVIDIA-NeMo/evaluator?style=social" height="17" align="absmiddle"/> [Evaluator](https://github.com/NVIDIA-NeMo/evaluator) - open-source library for scalable, reproducible evaluation of AI models and benchmarks

[Back to Table of Contents](#table-of-contents)

### Research

- <img src="https://img.shields.io/github/stars/lfnovo/open-notebook?style=social" height="17" align="absmiddle"/> [open-notebook](https://github.com/lfnovo/open-notebook) - an open-source implementation of Notebook LM with more flexibility and features
- <img src="https://img.shields.io/github/stars/ItzCrazyKns/Vane?style=social" height="17" align="absmiddle"/> [Vane](https://github.com/ItzCrazyKns/Vane) - an open-source AI-powered answering engine
- <img src="https://img.shields.io/github/stars/assafelovic/gpt-researcher?style=social" height="17" align="absmiddle"/> [gpt-researcher](https://github.com/assafelovic/gpt-researcher) - an LLM based autonomous agent that conducts deep local and web research on any topic and generates a long report with citations
- <img src="https://img.shields.io/github/stars/MODSetter/SurfSense?style=social" height="17" align="absmiddle"/> [SurfSense](https://github.com/MODSetter/SurfSense) - an open-source alternative to NotebookLM / Perplexity / Glean
- <img src="https://img.shields.io/github/stars/microsoft/RD-Agent?style=social" height="17" align="absmiddle"/> [RD-Agent](https://github.com/microsoft/RD-Agent) - automate the most critical and valuable aspects of the industrial R&D process
- <img src="https://img.shields.io/github/stars/langchain-ai/local-deep-researcher?style=social" height="17" align="absmiddle"/> [local-deep-researcher](https://github.com/langchain-ai/local-deep-researcher) - fully local web research and report writing assistant
- <img src="https://img.shields.io/github/stars/LearningCircuit/local-deep-research?style=social" height="17" align="absmiddle"/> [local-deep-research](https://github.com/LearningCircuit/local-deep-research) - an AI-powered research assistant for deep, iterative research
- <img src="https://img.shields.io/github/stars/murtaza-nasir/maestro?style=social" height="17" align="absmiddle"/> [maestro](https://github.com/murtaza-nasir/maestro) - an AI-powered research application designed to streamline complex research tasks

[Back to Table of Contents](#table-of-contents)

### Training and Fine-tuning

- <img src="https://img.shields.io/github/stars/p-e-w/heretic?style=social" height="17" align="absmiddle"/> [heretic](https://github.com/p-e-w/heretic) - training-free language model modification: remove censorship, suppress slop, reduce sycophancy, and more
- <img src="https://img.shields.io/github/stars/huggingface/sentence-transformers?style=social" height="17" align="absmiddle"/> [sentence-transformers](https://github.com/huggingface/sentence-transformers) - a Python library for using and training embedding and reranker models for applications like retrieval augmented generation, semantic search, and more
- <img src="https://img.shields.io/github/stars/huggingface/trl?style=social" height="17" align="absmiddle"/> [trl](https://github.com/huggingface/trl) - train transformer language models with reinforcement learning
- <img src="https://img.shields.io/github/stars/OpenRLHF/OpenRLHF?style=social" height="17" align="absmiddle"/> [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) - an easy-to-use, high-performance open-source RLHF framework built on Ray, vLLM, ZeRO-3 and HuggingFace Transformers, designed to make RLHF training simple and accessible
- <img src="https://img.shields.io/github/stars/THUDM/slime?style=social" height="17" align="absmiddle"/> [slime](https://github.com/THUDM/slime) - an LLM post-training framework for RL Scaling
- <img src="https://img.shields.io/github/stars/kiln-ai/kiln?style=social" height="17" align="absmiddle"/> [Kiln](https://github.com/kiln-ai/kiln) - build, evaluate, and optimize AI systems with evals, RAG, agents, fine-tuning, synthetic data generation, dataset management, and MCP
- <img src="https://img.shields.io/github/stars/radixark/miles?style=social" height="17" align="absmiddle"/> [miles](https://github.com/radixark/miles) - an enterprise-facing reinforcement learning framework for LLM and VLM post-training, forked from and co-evolving with slime
- <img src="https://img.shields.io/github/stars/meta-pytorch/OpenEnv?style=social" height="17" align="absmiddle"/> [OpenEnv](https://github.com/meta-pytorch/OpenEnv) - an interface library for RL post training with environments
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/nvidia-nemo/rl?style=social" height="17" align="absmiddle"/> [RL](https://github.com/nvidia-nemo/rl) - scalable toolkit for efficient model reinforcement
- <img src="https://img.shields.io/github/stars/e-p-armstrong/augmentoolkit?style=social" height="17" align="absmiddle"/> [augmentoolkit](https://github.com/e-p-armstrong/augmentoolkit) - train an open-source LLM on new facts
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/NVIDIA-NeMo/gym?style=social" height="17" align="absmiddle"/> [Gym](https://github.com/NVIDIA-NeMo/gym) - evaluate and improve models and agents using environments
- <img src="https://img.shields.io/github/stars/sgl-project/SpecForge?style=social" height="17" align="absmiddle"/> [SpecForge](https://github.com/sgl-project/SpecForge) - train speculative decoding models effortlessly and port them smoothly to SGLang serving

[Back to Table of Contents](#table-of-contents)

### Security and Sandboxing

- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/NVIDIA/OpenShell?style=social" height="17" align="absmiddle"/> [OpenShell](https://github.com/NVIDIA/OpenShell) - the safe, private runtime for autonomous AI agents from NVIDIA
- <img src="https://img.shields.io/github/stars/TencentCloud/CubeSandbox?style=social" height="17" align="absmiddle"/> [CubeSandbox](https://github.com/TencentCloud/CubeSandbox) - instant, concurrent, secure & lightweight sandbox for AI agents
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/NVIDIA/garak?style=social" height="17" align="absmiddle"/> [garak](https://github.com/NVIDIA/garak) - the LLM vulnerability scanner from NVIDIA
- <img src="https://img.shields.io/badge/NVIDIA-%25?logo=nvidia&labelColor=white" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/NVIDIA-NeMo/Guardrails?style=social" height="17" align="absmiddle"/> [Guardrails](https://github.com/NVIDIA-NeMo/Guardrails) - an open-source toolkit from NVIDIA for easily adding programmable guardrails to LLM-based conversational systems
- <img src="https://img.shields.io/github/stars/archestra-ai/OpenAPPA?style=social" height="17" align="absmiddle"/> [OpenAPPA](https://github.com/archestra-ai/OpenAPPA) - deterministic guardrails that don't break agents
- <img src="https://img.shields.io/github/stars/Root0ne/gguf-radar?style=social" height="17" align="absmiddle"/> [gguf-radar](https://github.com/Root0ne/gguf-radar) - checks LLM model files for hidden malware and poisoned chat templates without running them, and builds clean copies of GGUF files

[Back to Table of Contents](#table-of-contents)

### Miscellaneous

- <img src="https://img.shields.io/github/stars/upstash/context7?style=social" height="17" align="absmiddle"/> [context7](https://github.com/upstash/context7) - up-to-date code documentation for LLMs and AI code editors
- <img src="https://img.shields.io/github/stars/AsyncFuncAI/deepwiki-open?style=social" height="17" align="absmiddle"/> [deepwiki-open](https://github.com/AsyncFuncAI/deepwiki-open) - open source DeepWiki: AI-powered wiki generator for GitHub/Gitlab/Bitbucket repositories
- <img src="https://img.shields.io/github/stars/aliasrobotics/cai?style=social" height="17" align="absmiddle"/> [cai](https://github.com/aliasrobotics/cai) - Cybersecurity AI (CAI), the framework for AI Security
- <img src="https://img.shields.io/github/stars/murtaza-nasir/speakr?style=social" height="17" align="absmiddle"/> [speakr](https://github.com/murtaza-nasir/speakr) - a personal, self-hosted web application designed for transcribing audio recordings
- <img src="https://img.shields.io/github/stars/presenton/presenton?style=social" height="17" align="absmiddle"/> [presenton](https://github.com/presenton/presenton) - an open-source AI presentation generator and API
- <img src="https://img.shields.io/github/stars/VectorSpaceLab/OmniGen2?style=social" height="17" align="absmiddle"/> [OmniGen2](https://github.com/VectorSpaceLab/OmniGen2) - exploration to advanced multimodal generation
- <img src="https://img.shields.io/github/stars/TheAhmadOsman/4o-ghibli-at-home?style=social" height="17" align="absmiddle"/> [4o-ghibli-at-home](https://github.com/TheAhmadOsman/4o-ghibli-at-home) - a powerful, self-hosted AI photo stylizer built for performance and privacy
- <img src="https://img.shields.io/github/stars/Roy3838/Observer?style=social" height="17" align="absmiddle"/> [Observer](https://github.com/Roy3838/Observer) - local open-source micro-agents that observe, log and react, all while keeping your data private and secure
- <img src="https://img.shields.io/github/stars/minitap-ai/mobile-use?style=social" height="17" align="absmiddle"/> [mobile-use](https://github.com/minitap-ai/mobile-use) - a powerful, open-source AI agent that controls your Android or IOS device using natural language
- <img src="https://img.shields.io/github/stars/gabber-dev/gabber?style=social" height="17" align="absmiddle"/> [gabber](https://github.com/gabber-dev/gabber) - build AI applications that can see, hear, and speak using your screens, microphones, and cameras as inputs
- <img src="https://img.shields.io/github/stars/sevenreasons/promptcat?style=social" height="17" align="absmiddle"/> [promptcat](https://github.com/sevenreasons/promptcat) - a zero-dependency prompt manager/catalog/library in a single HTML file

[Back to Table of Contents](#table-of-contents)

## Hardware

- <img src="https://img.shields.io/badge/YouTube-black?logo=youtube&logoColor=white&labelColor=%23FF0000" height="17" align="absmiddle"/> [Alex Ziskind](https://www.youtube.com/@AZisk) - tests of pcs, laptops, gpus etc. capable of running LLMs
- <img src="https://img.shields.io/badge/YouTube-black?logo=youtube&logoColor=white&labelColor=%23FF0000" height="17" align="absmiddle"/> [Digital Spaceport](https://www.youtube.com/@DigitalSpaceport) - reviews of various builds designed for LLM inference
- <img src="https://img.shields.io/badge/YouTube-black?logo=youtube&logoColor=white&labelColor=%23FF0000" height="17" align="absmiddle"/> [Donato Capitella](https://www.youtube.com/@donatocapitella) - practical and insightful tutorials on running LLMs locally
- <img src="https://img.shields.io/badge/YouTube-black?logo=youtube&logoColor=white&labelColor=%23FF0000" height="17" align="absmiddle"/> [JetsonHacks](https://www.youtube.com/@JetsonHacks) - information about developing on NVIDIA Jetson Development Kits
- <img src="https://img.shields.io/badge/YouTube-black?logo=youtube&logoColor=white&labelColor=%23FF0000" height="17" align="absmiddle"/> [Miyconst](https://www.youtube.com/@Miyconst) - tests of various types of hardware capable of running LLMs
- [Kolosal - LLM Memory calculator](https://www.kolosal.ai/memory-calculator) - estimate the RAM requirements of any GGUF model instantly
- [LLM Inference VRAM & GPU Requirement Calculator](https://app.linpp2009.com/en/llm-gpu-memory-calculator) - calculate how many GPUs you need to deploy LLMs
- <img src="https://img.shields.io/github/stars/vosen/ZLUDA?style=social" height="17" align="absmiddle"/> [ZLUDA](https://github.com/vosen/ZLUDA) - CUDA on non-NVIDIA GPUs
- [Strix Halo AI Toolboxes](https://strix-halo-toolboxes.com/) - toolboxes for GenAI on AMD Ryzen AI MAX+: containerized environments for LLMs, Image Generation, and Fine-tuning
- [Strix Halo Wiki](https://strixhalo.wiki/) - a website to gather important information and practical guides for systems powered by AMD Ryzen AI MAX and MAX+ processors
- <img src="https://img.shields.io/github/stars/paudley/ai-notes?style=social" height="17" align="absmiddle"/> [ai-notes](https://github.com/paudley/ai-notes) - random AI notes for working with local models or playing around with random machine learning bits

[Back to Table of Contents](#table-of-contents)

## Tutorials

### Models

- <img src="https://img.shields.io/badge/YouTube-black?logo=youtube&logoColor=white&labelColor=%23FF0000" height="17" align="absmiddle"/> [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU)
- <img src="https://img.shields.io/github/stars/karpathy/nanochat?style=social" height="17" align="absmiddle"/> [nanochat](https://github.com/karpathy/nanochat) - a full-stack implementation of an LLM like ChatGPT in a single, clean, minimal, hackable, dependency-lite codebase, designed to run on a single 8XH100 node via scripts like speedrun.sh, that run the entire pipeline start to end
- <img src="https://img.shields.io/badge/YouTube-black?logo=youtube&logoColor=white&labelColor=%23FF0000" height="17" align="absmiddle"/> [Knowledge Distillation: How LLMs train each other](https://www.youtube.com/watch?v=jrJKRYAdh7I)
- <img src="https://img.shields.io/github/stars/iuliaturc/gguf-docs?style=social" height="17" align="absmiddle"/> [gguf-docs](https://github.com/iuliaturc/gguf-docs) - Docs for GGUF quantization (unofficial)
- <img src="https://img.shields.io/badge/arXiv-%2525?logo=arxiv&logoColor=white&labelColor=%23B31B1B&color=black" height="17" align="absmiddle"/> [Embarrassingly Simple Self-Distillation
Improves Code Generation](https://arxiv.org/pdf/2604.01193)

[Back to Table of Contents](#table-of-contents)

### Prompt Engineering

- <img src="https://img.shields.io/github/stars/dair-ai/Prompt-Engineering-Guide?style=social" height="17" align="absmiddle"/> [Prompt Engineering Guide](https://github.com/dair-ai/Prompt-Engineering-Guide) - guides, papers, lecture, notebooks and resources for prompt engineering
- <img src="https://img.shields.io/github/stars/NirDiamant/Prompt_Engineering?style=social" height="17" align="absmiddle"/> [Prompt Engineering by NirDiamant](https://github.com/NirDiamant/Prompt_Engineering) - a comprehensive collection of tutorials and implementations for Prompt Engineering techniques, ranging from fundamental concepts to advanced strategies
- <img src="https://img.shields.io/badge/Google-%234285F4?logo=google&logoColor=red" height="17" align="absmiddle"/> [Prompting guide 101](https://services.google.com/fh/files/misc/gemini-for-google-workspace-prompting-guide-101.pdf) - a quick-start handbook for effective prompts by Google
- <img src="https://img.shields.io/badge/Google-%234285F4?logo=google&logoColor=red" height="17" align="absmiddle"/> [Prompt Engineering by Google](https://drive.google.com/file/d/1AbaBYbEa_EbPelsT40-vj64L-2IwUJHy/view) - prompt engineering by Google
- <img src="https://img.shields.io/badge/Anthropic-%23191919?logo=anthropic" height="17" align="absmiddle"/> [Prompt Engineering by Anthropic](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview) - prompt engineering by Anthropic
- <img src="https://img.shields.io/badge/Anthropic-%23191919?logo=anthropic" height="17" align="absmiddle"/> [Prompt Engineering Interactive Tutorial](https://github.com/anthropics/courses/blob/master/prompt_engineering_interactive_tutorial/README.md) - Prompt Engineering Interactive Tutorial by Anthropic
- <img src="https://img.shields.io/badge/Anthropic-%23191919?logo=anthropic" height="17" align="absmiddle"/> [Real world prompting](https://github.com/anthropics/courses/blob/master/real_world_prompting/README.md) - real world prompting tutorial by Anthropic
- <img src="https://img.shields.io/badge/Anthropic-%23191919?logo=anthropic" height="17" align="absmiddle"/> [Prompt evaluations](https://github.com/anthropics/courses/blob/master/prompt_evaluations/README.md) - prompt evaluations course by Anthropic
- <img src="https://img.shields.io/github/stars/x1xhlol/system-prompts-and-models-of-ai-tools?style=social" height="17" align="absmiddle"/> [system-prompts-and-models-of-ai-tools](https://github.com/x1xhlol/system-prompts-and-models-of-ai-tools) - a collection of system prompts extracted from AI tools
- <img src="https://img.shields.io/github/stars/asgeirtj/system_prompts_leaks?style=social" height="17" align="absmiddle"/> [system_prompts_leaks](https://github.com/asgeirtj/system_prompts_leaks) - a collection of extracted System Prompts from popular chatbots like ChatGPT, Claude & Gemini
- <img src="https://img.shields.io/badge/OpenAI-%23412991?logo=openai" height="17" align="absmiddle"/> <img src="https://img.shields.io/github/stars/openai/codex?style=social" height="17" align="absmiddle"/> [Prompt from Codex](https://github.com/openai/codex/blob/main/codex-rs/core/prompt.md) - Prompt used to steer behavior of OpenAI's Codex

[Back to Table of Contents](#table-of-contents)

### Context Engineering

- <img src="https://img.shields.io/github/stars/davidkimai/Context-Engineering?style=social" height="17" align="absmiddle"/> [Context-Engineering](https://github.com/davidkimai/Context-Engineering) - a frontier, first-principles handbook inspired by Karpathy and 3Blue1Brown for moving beyond prompt engineering to the wider discipline of context design, orchestration, and optimization
- <img src="https://img.shields.io/github/stars/Meirtz/Awesome-Context-Engineering?style=social" height="17" align="absmiddle"/> [Awesome-Context-Engineering](https://github.com/Meirtz/Awesome-Context-Engineering) - a comprehensive survey on Context Engineering: from prompt engineering to production-grade AI systems

[Back to Table of Contents](#table-of-contents)

### Inference

- <img src="https://img.shields.io/github/stars/sybil-solutions/inference-optimisation-skill?style=social" height="17" align="absmiddle"/> [inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill) - agent skill for hill-climbing local LLM serving speed (decode, speculative decoding, prefill, KV, startup, TTFT) on any hardware and quantization
- <img src="https://img.shields.io/github/stars/vllm-project/production-stack?style=social" height="17" align="absmiddle"/> [vLLM Production Stack](https://github.com/vllm-project/production-stack) - vLLM’s reference system for K8S-native cluster-wide deployment with community-driven performance optimization

[Back to Table of Contents](#table-of-contents)

### Agents

- <img src="https://img.shields.io/github/stars/obra/superpowers?style=social" height="17" align="absmiddle"/> [superpowers](https://github.com/obra/superpowers) - an agentic skills framework & software development methodology that works
- <img src="https://img.shields.io/github/stars/NirDiamant/GenAI_Agents?style=social" height="17" align="absmiddle"/> [GenAI Agents](https://github.com/NirDiamant/GenAI_Agents) - tutorials and implementations for various Generative AI Agent techniques
- <img src="https://img.shields.io/github/stars/ashishpatel26/500-AI-Agents-Projects?style=social" height="17" align="absmiddle"/> [500+ AI Agent Projects](https://github.com/ashishpatel26/500-AI-Agents-Projects) - a curated collection of AI agent use cases across various industries
- <img src="https://img.shields.io/github/stars/humanlayer/12-factor-agents?style=social" height="17" align="absmiddle"/> [12-Factor Agents](https://github.com/humanlayer/12-factor-agents) - principles for building reliable LLM applications
- <img src="https://img.shields.io/github/stars/NirDiamant/agents-towards-production?style=social" height="17" align="absmiddle"/> [Agents towards production](https://github.com/NirDiamant/agents-towards-production) - end-to-end, code-first tutorials covering every layer of production-grade GenAI agents, guiding you from spark to scale with proven patterns and reusable blueprints for real-world launches
- <img src="https://img.shields.io/github/stars/agentsmd/agents.md?style=social" height="17" align="absmiddle"/> [agents.md](https://github.com/agentsmd/agents.md) - a simple, open format for guiding coding agents
- <img src="https://img.shields.io/github/stars/agentskills/agentskills?style=social" height="17" align="absmiddle"/> [Agent Skills](https://github.com/agentskills/agentskills) - a simple, open format for giving agents new capabilities and expertise
- <img src="https://img.shields.io/github/stars/huggingface/skills?style=social" height="17" align="absmiddle"/> [skills](https://github.com/huggingface/skills) - Hugging Face Skills are definitions for AI/ML tasks like dataset creation, model training and evaluation
- <img src="https://img.shields.io/github/stars/sybil-solutions/skill-distill?style=social" height="17" align="absmiddle"/> [skill-distill](https://github.com/sybil-solutions/skill-distill) - distill a good Claude Code / Codex session into a skill an open-weight model can follow to reproduce the task
- <img src="https://img.shields.io/github/stars/oxbshw/LLM-Agents-Ecosystem-Handbook?style=social" height="17" align="absmiddle"/> [LLM Agents & Ecosystem Handbook](https://github.com/oxbshw/LLM-Agents-Ecosystem-Handbook) - one-stop handbook for building, deploying, and understanding LLM agents with 60+ skeletons, tutorials, ecosystem guides, and evaluation tools
- <img src="https://img.shields.io/badge/Google-%234285F4?logo=google&logoColor=red" height="17" align="absmiddle"/> [601 real-world gen AI use cases](https://cloud.google.com/transform/101-real-world-generative-ai-use-cases-from-industry-leaders) - 601 real-world gen AI use cases from the world's leading organizations by Google
- <img src="https://img.shields.io/badge/OpenAI-%23412991?logo=openai" height="17" align="absmiddle"/> [A practical guide to building agents](https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf) - a practical guide to building agents by OpenAI

[Back to Table of Contents](#table-of-contents)

### Retrieval-Augmented Generation

- <img src="https://img.shields.io/github/stars/NirDiamant/RAG_Techniques?style=social" height="17" align="absmiddle"/> [RAG Techniques](https://github.com/NirDiamant/RAG_Techniques) - various advanced techniques for Retrieval-Augmented Generation (RAG) systems
- <img src="https://img.shields.io/github/stars/NirDiamant/Controllable-RAG-Agent?style=social" height="17" align="absmiddle"/> [Controllable RAG Agent](https://github.com/NirDiamant/Controllable-RAG-Agent) - an advanced Retrieval-Augmented Generation (RAG) solution for complex question answering that uses sophisticated graph based algorithm to handle the tasks
- <img src="https://img.shields.io/github/stars/lokeswaran-aj/langchain-rag-cookbook?style=social" height="17" align="absmiddle"/> [LangChain RAG Cookbook](https://github.com/lokeswaran-aj/langchain-rag-cookbook) - a collection of modular RAG techniques, implemented in LangChain + Python

[Back to Table of Contents](#table-of-contents)

### Miscellaneous

- <img src="https://img.shields.io/github/stars/jamesob/local-llm?style=social" height="17" align="absmiddle"/> [local-llm](https://github.com/jamesob/local-llm) - everything jamesob knows about running LLMs locally
- [Self-hosted AI coding that just works](https://www.reddit.com/r/LocalLLaMA/comments/1lt4y1z/selfhosted_ai_coding_that_just_works/)

[Back to Table of Contents](#table-of-contents)

## Communities

- <img src="https://img.shields.io/reddit/subreddit-subscribers/LocalLLaMA?style=social" height="17" align="absmiddle"/> [LocalLLaMA](https://www.reddit.com/r/LocalLLaMA)
- <img src="https://img.shields.io/reddit/subreddit-subscribers/LLMDevs?style=social" height="17" align="absmiddle"/> [LLMDevs](https://www.reddit.com/r/LLMDevs)
- <img src="https://img.shields.io/reddit/subreddit-subscribers/LocalLLM?style=social" height="17" align="absmiddle"/> [LocalLLM](https://www.reddit.com/r/LocalLLM)
- <img src="https://img.shields.io/reddit/subreddit-subscribers/LocalAIServers?style=social" height="17" align="absmiddle"/> [LocalAIServers](https://www.reddit.com/r/LocalAIServers/)
- [<img src="https://img.shields.io/badge/GenAI_monitor-black?logo=telegram&logoColor=white&labelColor=%2326A5E4" height="17" align="absmiddle" alt="GenAI monitor">](https://t.me/genaimon) - monitoring updates & fresh releases related to LLMs, diffusion models and Generative AI
- [<img src="https://img.shields.io/badge/0xSero-black?logo=x&logoColor=white&labelColor=%23555555" height="17" align="absmiddle" alt="0xSero">](https://x.com/0xSero) - hands-on experiments with multi-GPU setups, model quantization and local LLM inference
- [<img src="https://img.shields.io/badge/MiaAI__lab-black?logo=x&logoColor=white&labelColor=%23555555" height="17" align="absmiddle" alt="MiaAI_lab">](https://x.com/MiaAI_lab) - deployment recipes, benchmarks and inference optimizations for running large open models on NVIDIA DGX Spark and RTX GPUs


[Back to Table of Contents](#table-of-contents)

# Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on how to get started.
