# Getting Started with Llama Stack

Welcome to the Llama Stack Learning Project! This guide will help you set up and run the examples in this repository.

## Prerequisites

### System Requirements
- **Python**: 3.9 or higher
- **Memory**: 8GB RAM minimum (16GB recommended)
- **Storage**: 10GB free space for models
- **OS**: Linux, macOS, or Windows with WSL2

### Software Dependencies
- Podman (optional, for containerized deployments)
- Git
- Python package manager (pip)

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/gciavarrini/llama-stack-training.git
cd llama-stack-training
```

### 2. Set up Python Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/macOS:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Install Llama Stack
```bash
pip install llama-stack
pip install llama-stack-client
```

## Setting up Llama Stack Server

### Option 1: Local Setup
```bash
# Start Llama Stack server
llama-stack run --port 5001

# The server will be available at http://localhost:5001
```

### Option 2: Podman Setup
```bash
# Pull and run Llama Stack container
podman run -d \
  --name llama-stack \
  -p 5001:5001 \
  llamastack/llamastack:latest

# Check if running
podman ps
```

### Option 3: Ollama Integration
```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Download a Llama model
ollama pull llama3.2:3b

# Configure Llama Stack to use Ollama
llama-stack configure --provider ollama
```

## Running Your First Example

### 1. Basic Chat
```bash
cd 01-basic-inference
python simple_chat.py
```

### 2. Memory-Aware Chat
```bash
cd 02-memory-systems
python conversation_memory.py
```

### 3. Safe Chat with Content Filtering
```bash
cd 03-safety-shields
python content_safety.py
```

## Project Structure Overview

```
llama-stack-training/
├── 01-basic-inference/     # Text generation and chat basics
├── 02-memory-systems/      # Conversation memory management
├── 03-safety-shields/      # Content safety and filtering
├── 04-agents-tools/        # AI agents with tool integration
├── 05-fine-tuning/         # Model customization
├── 06-rag-applications/    # Knowledge-enhanced chat
├── docs/                   # Documentation
├── examples/               # Real-world applications
├── scripts/                # Utility scripts
└── tests/                  # Test cases
```

## Configuration

### Environment Variables
Create a `.env` file in the project root:
```bash
# Llama Stack Configuration
LLAMA_STACK_URL=http://localhost:5001
DEFAULT_MODEL=meta-llama/Llama-3.2-3B-Instruct

# Optional: API Keys for external services
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key

# Logging
LOG_LEVEL=INFO
```

### Model Configuration
```bash
# List available models
llama-stack models list

# Download additional models
llama-stack models download meta-llama/Llama-3.2-1B-Instruct
llama-stack models download meta-llama/Llama-3.2-8B-Instruct
```

## Troubleshooting

### Common Issues

#### 1. Connection Error
```
Error: Cannot connect to Llama Stack server
```
**Solution**: Ensure the server is running on the correct port:
```bash
# Check if server is running
curl http://localhost:5001/health

# Restart server if needed
llama-stack run --port 5001
```

#### 2. Model Not Found
```
Error: Model 'meta-llama/Llama-3.2-3B-Instruct' not found
```
**Solution**: Download the required model:
```bash
llama-stack models download meta-llama/Llama-3.2-3B-Instruct
```

#### 3. Memory Issues
```
Error: CUDA out of memory
```
**Solution**: Use a smaller model or reduce batch size:
```python
# In your code, use smaller models
model_id = "meta-llama/Llama-3.2-1B-Instruct"

# Or reduce context length
max_tokens = 256
```

#### 4. Permission Errors
```
PermissionError: [Errno 13] Permission denied
```
**Solution**: Check file permissions and virtual environment:
```bash
# Fix permissions
chmod +x scripts/*.py

# Ensure virtual environment is activated
source venv/bin/activate
```

## Next Steps

1. **Explore Examples**: Start with `01-basic-inference/simple_chat.py`
2. **Read Tutorials**: Check the `docs/` directory for detailed guides
3. **Try Real Applications**: Look at `examples/` for practical use cases
4. **Customize Models**: Experiment with fine-tuning in `05-fine-tuning/`
5. **Build RAG Apps**: Create knowledge-enhanced applications in `06-rag-applications/`

## Getting Help

- **Documentation**: Browse the `docs/` directory
- **Issues**: Check existing issues or create a new one
- **Community**: Join the Llama Stack community forums
- **Official Docs**: Visit [llama-stack.readthedocs.io](https://llama-stack.readthedocs.io/)

## Contributing

We welcome contributions! Please see `CONTRIBUTING.md` for guidelines.

## License

This project is licensed under the MIT License - see the `LICENSE` file for details.

---

Happy learning with Llama Stack! 🦙✨


## Final Notes - September 2025

This documentation represents the final state of the culinary AI project.
All major features have been implemented and tested successfully.
