# Medical Document Summarization System

AI-powered medical document extraction and summarization using multi-agent architecture.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [API Reference](#api-reference)
- [Troubleshooting](#troubleshooting)
- [Project Structure](#project-structure)
- [Contributing](#contributing)

---

## 🎯 Overview

This system processes medical documents (PDF, DOCX) and automatically extracts structured information using 11 specialized AI agents:

- **Claimant Demographics** - Name, DOB, height, weight
- **Medical Practitioners** - Doctors, specialists, appointments
- **Diagnoses** - Conditions, symptoms, investigations
- **Treatments** - Therapies, rehabilitation, medications
- **Pathology** - Lab results, test findings
- **Functional Capacity** - Physical and psychological abilities
- **Return to Work** - Work capacity, prognosis
- **BPS Factors** - Biopsychosocial factors
- **Medical History** - Timeline of events
- **And more...**

**Key Benefits:**
- ⚡ **Fast**: Process 100-page documents in 3-5 minutes
- 🎯 **Accurate**: 92%+ confidence scores with intelligent deduplication
- 📊 **Structured**: JSON output with citations to source pages
- 🔄 **Incremental**: Smart updates when new documents arrive

---

## ✨ Features

- ✅ Multi-agent AI extraction (11 specialized agents)
- ✅ OCR with Azure Document Intelligence (handles handwritten notes)
- ✅ Intelligent practitioner deduplication (ReAct agent)
- ✅ Citation tracking (links every fact to source page)
- ✅ Parallel processing (agents run simultaneously)
- ✅ RESTful API (FastAPI with Swagger docs)
- ✅ Document chunking (handles 200+ page documents)
- ✅ Quality validation (confidence scoring, schema validation)
- ✅ Incremental updates (smart merging of new documents)

---

## 📦 Prerequisites

### Required

- **Python 3.10+**
- **Azure Subscription** with access to:
  - Azure OpenAI Service (GPT-4 Turbo)
  - Azure Document Intelligence
  - Azure Blob Storage
- **Azure CLI** (for authentication)

### Optional

- Docker (for containerized deployment)
- Visual Studio Code (recommended IDE)

---

## 🚀 Installation

### Step 1: Clone Repository

```bash
git clone <your-repo-url>
cd medical-doc-summarization
```

### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python --version  # Should be 3.10+
pip list | grep azure  # Should see azure packages
```

---

## ⚙️ Configuration

### Step 1: Create `.env` File

Create a `.env` file in the project root:

```bash
# Azure OpenAI Configuration
AZURE_OPENAI_ENDPOINT=https://your-openai-resource.openai.azure.com
AZURE_OPENAI_API_VERSION=2025-01-01-preview
AZURE_OPENAI_DEPLOYMENT=med-doc-gpt-4.1

# Azure Document Intelligence
DOCUMENT_INTELLIGENCE_ENDPOINT=https://your-di-resource.cognitiveservices.azure.com

# Azure Blob Storage
BLOB_STORAGE_ENDPOINT=https://yourstorageaccount.blob.core.windows.net
STORAGE_ACCOUNT_NAME=yourstorageaccount
INGESTION_CONTAINER=mds-ingestion
EXTRACTION_CONTAINER=mds-content
OUTPUT_CONTAINER=mds-output

# Processing Settings
PAGES_PER_REQUEST=30
PAGES_PER_CHUNK=10
LLM_TEMPERATURE=0.0
LLM_MAX_TOKENS=16000
```

### Step 2: Create Azure Blob Storage Containers

```bash
# Using Azure CLI
az storage container create --name medical-docs-ingestion --account-name yourstorageaccount
az storage container create --name medical-docs-content --account-name yourstorageaccount
az storage container create --name medical-docs-output --account-name yourstorageaccount
```

Or create them via Azure Portal: Storage Account → Containers → + Container

### Step 3: Azure Authentication

```bash
# Login to Azure
az login

# Set subscription (if you have multiple)
az account set --subscription "Your Subscription Name"

# Verify you're logged in
az account show
```

**Important**: The application uses `DefaultAzureCredential`, which automatically uses your Azure CLI login. No API keys needed in code! 🎉

---

## 🏃 Quick Start

### Option 1: Local Development Server

```bash
# Start the FastAPI server
uvicorn src.api.main:app --reload --port 8000
```

**Access:**
- API: http://localhost:8000
- Interactive Docs: http://localhost:8000/docs
- Health Check: http://localhost:8000/health

### Option 2: Using Local Script

```bash
# Process a single document
python scripts/run_local.py process path/to/document.pdf --claim-id CLAIM_001

# Test a specific agent
python scripts/run_local.py test-agent demographics path/to/document.pdf
```

---

## 📖 Usage

### Verify System is Running

```bash
# Health check
curl http://localhost:8000/health/

# Expected response:
# {"status": "healthy", "services": {}}
```

### Upload and Process a Document

#### Single Document Upload

```bash
curl -X POST "http://localhost:8000/api/v1/upload/single" \
  -F "file=@medical_report.pdf" \
  -F "claim_id=CLAIM_001" \
  -F "document_type=gp_report"
```

**Response:**
```json
{
  "success": true,
  "file_name": "medical_report.pdf",
  "claim_id": "CLAIM_001",
  "output_file": "CLAIM_001_medical_report_20241118_extraction.json",
  "message": "Processing completed successfully"
}
```

#### Multiple Documents Upload

```bash
curl -X POST "http://localhost:8000/api/v1/upload/multiple" \
  -F "files=@gp_report.pdf" \
  -F "files=@specialist_report.pdf" \
  -F "claim_id=CLAIM_001" \
  -F "document_types=gp_report,specialist_report"
```

**Response:**
```json
{
  "success": true,
  "message": "Processed 2/2 documents successfully",
  "total_files": 2,
  "successful_files": 2,
  "failed_files": 0,
  "results": [
    {
      "success": true,
      "file_name": "gp_report.pdf",
      "output_file": "CLAIM_001_gp_report_20241118_extraction.json"
    },
    {
      "success": true,
      "file_name": "specialist_report.pdf",
      "output_file": "CLAIM_001_specialist_report_20241118_extraction.json"
    }
  ]
}
```

### Retrieve Extraction Results

```bash
# List all extractions
curl http://localhost:8000/api/v1/extractions

# Get specific extraction
curl http://localhost:8000/api/v1/extractions/CLAIM_001_medical_report_20241118_extraction.json
```

**Response Structure:**
```json
{
  "file_name": "CLAIM_001_medical_report_20241118_extraction.json",
  "content": {
    "ClaimantDemographicsAgent": [{
      "name": "John Smith",
      "date_of_birth": "15/03/1980",
      "height_cm": 175.0,
      "weight_kg": 80.0,
      "original_claim_condition": "Lower back pain",
      "diagnosis_date": "10/01/2024",
      "page_numbers": [1, 2]
    }],
    "MedicalPractitionerAgent": [{
      "provider_name": "Dr. Sarah Johnson",
      "title_role": "Orthopedic Specialist",
      "date_of_first_appointment": "15/01/2024",
      "date_of_most_recent_appointment": "15/03/2024",
      "consultation_type": "regular_treater",
      "page_numbers": [1, 5, 12]
    }],
    "DiagnosisAgent": [{
      "diagnoses": [...],
      "symptoms": [...],
      "investigations": [...]
    }],
    "_metadata": {
      "total_agents": 11,
      "successful_agents": 11,
      "total_pages": 25
    }
  }
}
```

### Using Python Client

```python
import requests

# Upload document
with open("medical_report.pdf", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/v1/upload/single",
        files={"file": f},
        data={
            "claim_id": "CLAIM_001",
            "document_type": "gp_report"
        }
    )

result = response.json()
print(f"Processing completed: {result['success']}")
print(f"Output file: {result['output_file']}")

# Retrieve extraction
extraction_response = requests.get(
    f"http://localhost:8000/api/v1/extractions/{result['output_file']}"
)

extraction_data = extraction_response.json()
demographics = extraction_data["content"]["ClaimantDemographicsAgent"][0]
print(f"Claimant: {demographics['name']}")
print(f"DOB: {demographics['date_of_birth']}")
```

### Using the Swagger UI

1. Open browser: http://localhost:8000/docs
2. Click on `/api/v1/upload/single` endpoint
3. Click "Try it out"
4. Fill in parameters:
   - **file**: Choose your PDF
   - **claim_id**: Enter claim ID (e.g., CLAIM_001)
   - **document_type**: Select from dropdown (e.g., gp_report)
5. Click "Execute"
6. View response below

---

## 📚 API Reference

### Document Types

Valid values for `document_type` parameter:

- `gp_report` - General Practitioner report
- `specialist_report` - Specialist report (cardiologist, neurologist, etc.)
- `pathology_report` - Laboratory test results
- `imaging_report` - X-ray, MRI, CT scan reports
- `medical_certificate` - Work fitness certificates
- `hospital_discharge` - Hospital discharge summaries
- `questionnaire` - Medical questionnaires/forms
- `patient_notes` - Patient's personal notes
- `other` - Other medical documents

### Claim Types

Valid values for `claim_type` parameter (optional, defaults to `aware_ip`):

- `aware_ip` - Aware Income Protection
- `retail_tpd` - Retail Total and Permanent Disability
- `retail_ip` - Retail Income Protection

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health/` | Health check |
| POST | `/api/v1/upload/single` | Upload single document |
| POST | `/api/v1/upload/multiple` | Upload multiple documents |
| GET | `/api/v1/extractions` | List all extractions |
| GET | `/api/v1/extractions/{file_name}` | Get specific extraction |
| GET | `/api/v1/claim/{claim_id}/documents` | List documents for claim |

### Response Codes

| Code | Meaning |
|------|---------|
| 200 | Success |
| 400 | Bad Request (invalid input) |
| 404 | Not Found (extraction doesn't exist) |
| 413 | Payload Too Large (file > 50MB) |
| 422 | Unprocessable Entity (validation error) |
| 500 | Internal Server Error |

---

## 🐛 Troubleshooting

### Common Issues

#### 1. "DefaultAzureCredential failed to retrieve a token"

**Problem**: Not authenticated with Azure

**Solution**:
```bash
az login
az account show  # Verify you're logged in
```

#### 2. "Module not found" errors

**Problem**: Dependencies not installed or wrong Python version

**Solution**:
```bash
python --version  # Check version (must be 3.10+)
pip install -r requirements.txt --upgrade
```

#### 3. "Container not found" error

**Problem**: Blob storage containers don't exist

**Solution**:
```bash
# Create containers
az storage container create --name medical-docs-ingestion \
  --account-name yourstorageaccount

az storage container create --name medical-docs-content \
  --account-name yourstorageaccount

az storage container create --name medical-docs-output \
  --account-name yourstorageaccount
```

#### 4. Processing takes too long (> 10 minutes)

**Problem**: Large document or API throttling

**Solutions**:
- Check document size: `ls -lh your_document.pdf`
- Reduce pages per chunk in `.env`: `PAGES_PER_CHUNK=5`
- Check Azure OpenAI quota: Azure Portal → OpenAI → Quotas

#### 5. "OCR returned empty results"

**Problem**: Document is all images or poor quality

**Solution**:
- Ensure PDF is not password-protected
- Check document quality (scanned documents need good resolution)
- Try re-scanning document at higher DPI (300+)

#### 6. "'CollationAgent' object has no attribute 'deduplicator'"

**Problem**: Old code version or incomplete update

**Solution**:
```bash
git pull origin main  # Get latest code
# Or check src/agents/collation_agent.py line 22-28
# Should use self.practitioner_deduplicator not self.deduplicator
```

### Debug Mode

Enable detailed logging:

```bash
# Set log level to DEBUG in .env
LOG_LEVEL=DEBUG

# Or set environment variable
export LOG_LEVEL=DEBUG
uvicorn src.api.main:app --reload --log-level debug
```

### Testing Individual Components

```bash
# Test OCR only
python scripts/diagnose_issue.py

# Test specific agent
python scripts/run_local.py test-agent demographics path/to/document.pdf

# Run all diagnostics
python scripts/verify_fixes.py
```

### Check Logs

```bash
# View logs
tail -f logs/local_run.log

# Search for errors
grep ERROR logs/local_run.log
```

---

## 📁 Project Structure

```
medical-doc-summarization/
│
├── src/
│   ├── agents/                    # 11 specialized AI agents
│   │   ├── base_agent.py         # Base agent class
│   │   ├── supervisor_agent.py   # Orchestrator
│   │   ├── collation_agent.py    # Result merger
│   │   └── extraction_agents/    # Specialized agents
│   │       ├── claimant_demographics_agent.py
│   │       ├── medical_practitioner_agent.py
│   │       ├── diagnosis_agent.py
│   │       └── ... (8 more)
│   │
│   ├── infrastructure/            # External service integrations
│   │   ├── ocr/                  # Azure Document Intelligence
│   │   ├── llm/                  # Azure OpenAI
│   │   └── storage/              # Azure Blob Storage
│   │
│   ├── application/               # Business logic
│   │   └── services/
│   │       ├── document_processing_service.py
│   │       ├── extraction_service.py
│   │       └── summarization_service.py
│   │
│   ├── domain/                    # Core business entities
│   │   ├── entities.py
│   │   ├── value_objects.py
│   │   └── exceptions.py
│   │
│   └── api/                       # FastAPI REST API
│       ├── main.py
│       └── routes/
│
├── config/                        # Configuration
│   ├── settings.py               # Environment config
│   ├── prompts.py                # AI prompts (centralized)
│   └── logging_config.py
│
├── scripts/                       # Development scripts
│   ├── run_local.py              # Local testing
│   ├── diagnose_issue.py         # Diagnostics
│   └── verify_fixes.py           # Verification
│
├── tests/                         # Test suite
│   ├── unit/                     # Unit tests
│   ├── integration/              # Integration tests
│   └── conftest.py               # Test fixtures
│
├── .env                          # Environment variables (create this)
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Docker configuration
└── README.md                     # This file
```

---

## 🤝 Contributing

### Development Workflow

1. **Create feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make changes**
   - Follow existing code structure
   - Add tests for new functionality
   - Update documentation

3. **Run tests**
   ```bash
   pytest tests/ -v
   ```

4. **Format code**
   ```bash
   black src/ tests/
   flake8 src/ tests/
   ```

5. **Commit and push**
   ```bash
   git add .
   git commit -m "feat: your feature description"
   git push origin feature/your-feature-name
   ```

6. **Create Pull Request**

### Code Standards

- **Python Style**: PEP 8 (use Black formatter)
- **Type Hints**: Always use type hints
- **Docstrings**: Google-style docstrings
- **Testing**: Minimum 80% code coverage
- **Commits**: Follow Conventional Commits

### Adding New Agents

See [Developer Guide](docs/developer_guide.md) for detailed instructions on:
- Creating new extraction agents
- Adding prompts
- Integrating with collation
- Writing tests

---

## 📊 Performance Benchmarks

Typical processing times (on standard Azure resources):

| Document Size | Processing Time | Estimated Cost |
|---------------|-----------------|----------------|
| 10-25 pages | 1-2 minutes | $0.50 - $1.00 |
| 26-50 pages | 2-3 minutes | $1.00 - $2.00 |
| 51-100 pages | 3-5 minutes | $2.00 - $4.00 |
| 101-200 pages | 10-15 minutes | $5.00 - $10.00 |

**Cost Breakdown:**
- Azure OpenAI (GPT-4 Turbo): ~70% of cost
- Azure Document Intelligence: ~25% of cost
- Azure Storage & other: ~5% of cost

---

## 📄 License

MIT

---

## 🆘 Support

- **Issues**: [GitHub Issues](your-repo-url/issues)
- **Documentation**: [Confluence Pages](your-confluence-url)
- **Email**: your-support-email@company.com

---

## 🙏 Acknowledgments

- Built with [FastAPI](https://fastapi.tiangolo.com/)
- Powered by [Azure OpenAI](https://azure.microsoft.com/en-us/products/ai-services/openai-service)
- OCR by [Azure Document Intelligence](https://azure.microsoft.com/en-us/products/ai-services/ai-document-intelligence)

---

## 📈 Roadmap

- [ ] Web UI for Claims Consultants
- [ ] Real-time processing status updates
- [ ] Batch processing support
- [ ] Advanced analytics dashboard
- [ ] Multi-language support
- [ ] Custom agent framework

---

**Version:** 1.0.0  
**Last Updated:** November 2024  
**Status:** Production Ready ✅