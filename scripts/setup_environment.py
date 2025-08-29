#!/usr/bin/env python3
"""
Environment Setup Script for Llama Stack Training
================================================

Automated setup script for the Llama Stack learning environment.
Run this script to configure your system and download required models.
"""

import os
import subprocess
import sys
import asyncio
import json
from pathlib import Path
from typing import List, Dict, Any


class EnvironmentSetup:
    """Handles environment setup for Llama Stack training."""
    
    def __init__(self):
        """Initialize setup manager."""
        self.project_root = Path(__file__).parent.parent
        self.venv_path = self.project_root / "venv"
        self.requirements_file = self.project_root / "requirements.txt"
        
    def check_python_version(self) -> bool:
        """Check if Python version is compatible."""
        version = sys.version_info
        print(f"🐍 Python version: {version.major}.{version.minor}.{version.micro}")
        
        if version.major >= 3 and version.minor >= 9:
            print("✅ Python version is compatible")
            return True
        else:
            print("❌ Python 3.9+ required")
            return False
    
    def create_virtual_environment(self) -> bool:
        """Create virtual environment if it doesn't exist."""
        if self.venv_path.exists():
            print("✅ Virtual environment already exists")
            return True
        
        try:
            print("🔧 Creating virtual environment...")
            subprocess.run([
                sys.executable, "-m", "venv", str(self.venv_path)
            ], check=True)
            print("✅ Virtual environment created successfully")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to create virtual environment: {e}")
            return False
    
    def get_pip_command(self) -> str:
        """Get the pip command for the virtual environment."""
        if os.name == 'nt':  # Windows
            return str(self.venv_path / "Scripts" / "pip")
        else:  # Unix-like
            return str(self.venv_path / "bin" / "pip")
    
    def install_requirements(self) -> bool:
        """Install Python dependencies."""
        if not self.requirements_file.exists():
            print("❌ requirements.txt not found")
            return False
        
        try:
            pip_cmd = self.get_pip_command()
            print("📦 Installing Python dependencies...")
            
            subprocess.run([
                pip_cmd, "install", "--upgrade", "pip"
            ], check=True)
            
            subprocess.run([
                pip_cmd, "install", "-r", str(self.requirements_file)
            ], check=True)
            
            print("✅ Dependencies installed successfully")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install dependencies: {e}")
            return False
    
    def check_podman(self) -> bool:
        """Check if Podman is available."""
        try:
            result = subprocess.run(
                ["podman", "--version"], 
                capture_output=True, 
                text=True
            )
            if result.returncode == 0:
                print(f"🐙 Podman available: {result.stdout.strip()}")
                return True
        except FileNotFoundError:
            pass
        
        print("⚠️ Podman not found (optional)")
        return False
    
    def check_ollama(self) -> bool:
        """Check if Ollama is available."""
        try:
            result = subprocess.run(
                ["ollama", "--version"], 
                capture_output=True, 
                text=True
            )
            if result.returncode == 0:
                print(f"🦙 Ollama available: {result.stdout.strip()}")
                return True
        except FileNotFoundError:
            pass
        
        print("⚠️ Ollama not found (optional)")
        return False
    
    def create_env_file(self) -> bool:
        """Create .env file with default configuration."""
        env_file = self.project_root / ".env"
        
        if env_file.exists():
            print("✅ .env file already exists")
            return True
        
        env_content = """# Llama Stack Configuration
LLAMA_STACK_URL=http://localhost:5001
DEFAULT_MODEL=meta-llama/Llama-3.2-3B-Instruct

# Optional: External API Keys
# OPENAI_API_KEY=your_openai_key_here
# ANTHROPIC_API_KEY=your_anthropic_key_here

# Logging Configuration
LOG_LEVEL=INFO
LOG_FILE=logs/llama_stack.log

# Model Configuration
MAX_CONTEXT_LENGTH=4096
DEFAULT_TEMPERATURE=0.7
DEFAULT_MAX_TOKENS=512

# Safety Configuration
ENABLE_SAFETY_FILTERS=true
SAFETY_THRESHOLD=0.8
"""
        
        try:
            env_file.write_text(env_content)
            print("✅ Created .env configuration file")
            return True
        except Exception as e:
            print(f"❌ Failed to create .env file: {e}")
            return False
    
    def create_directories(self) -> bool:
        """Create necessary directories."""
        directories = [
            "logs",
            "models",
            "data",
            "checkpoints",
            "temp"
        ]
        
        try:
            for directory in directories:
                dir_path = self.project_root / directory
                dir_path.mkdir(exist_ok=True)
            
            print("✅ Created project directories")
            return True
        except Exception as e:
            print(f"❌ Failed to create directories: {e}")
            return False
    
    def test_llama_stack_import(self) -> bool:
        """Test if Llama Stack can be imported."""
        try:
            python_cmd = str(self.venv_path / "bin" / "python") if os.name != 'nt' else str(self.venv_path / "Scripts" / "python")
            
            result = subprocess.run([
                python_cmd, "-c", 
                "import llama_stack_client; print('✅ Llama Stack client import successful')"
            ], capture_output=True, text=True)
            
            if result.returncode == 0:
                print(result.stdout.strip())
                return True
            else:
                print(f"❌ Import test failed: {result.stderr}")
                return False
                
        except Exception as e:
            print(f"❌ Import test error: {e}")
            return False
    
    def generate_setup_report(self, results: Dict[str, bool]) -> str:
        """Generate setup report."""
        report = ["📋 Setup Report", "=" * 40]
        
        for step, success in results.items():
            status = "✅" if success else "❌"
            report.append(f"{status} {step}")
        
        # Add recommendations
        report.append("\n🎯 Next Steps:")
        
        if all(results.values()):
            report.append("✅ All setup steps completed successfully!")
            report.append("👉 Run: cd 01-basic-inference && python simple_chat.py")
        else:
            report.append("⚠️ Some setup steps failed. Please review and fix issues.")
            
            if not results.get("Python Version Check", True):
                report.append("📥 Install Python 3.9+ from https://python.org")
            
            if not results.get("Dependencies Installation", True):
                report.append("📦 Try: pip install -r requirements.txt")
        
        # Optional recommendations
        if not results.get("Podman Check", False):
            report.append("🐙 Optional: Install Podman for containerized deployments")
        
        if not results.get("Ollama Check", False):
            report.append("🦙 Optional: Install Ollama for local model serving")
        
        return "\n".join(report)
    
    async def run_setup(self) -> Dict[str, bool]:
        """Run complete setup process."""
        print("🚀 Starting Llama Stack Training Environment Setup")
        print("=" * 60)
        
        results = {}
        
        # Core setup steps
        results["Python Version Check"] = self.check_python_version()
        results["Virtual Environment"] = self.create_virtual_environment()
        results["Dependencies Installation"] = self.install_requirements()
        results["Environment Configuration"] = self.create_env_file()
        results["Directory Creation"] = self.create_directories()
        results["Import Test"] = self.test_llama_stack_import()
        
        # Optional checks
        results["Podman Check"] = self.check_podman()
        results["Ollama Check"] = self.check_ollama()
        
        # Generate and display report
        report = self.generate_setup_report(results)
        print(f"\n{report}")
        
        return results


async def main():
    """Main setup function."""
    setup = EnvironmentSetup()
    results = await setup.run_setup()
    
    # Exit with appropriate code
    if all(results[key] for key in results if key not in ["Podman Check", "Ollama Check"]):
        print("\n🎉 Setup completed successfully!")
        sys.exit(0)
    else:
        print("\n⚠️ Setup completed with warnings. Check the report above.")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
