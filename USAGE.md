# Usage Instructions

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Ensure Java is available** (required for PySpark):
   ```bash
   # Check if Java is installed
   java -version
   ```

   If Java is not installed:
   ```bash
   # Ubuntu/Debian:
   sudo apt-get install openjdk-11-jdk

   # macOS with Homebrew:
   brew install openjdk@11

   # conda users:
   conda install openjdk=11
   ```

   **Note:** The scripts auto-detect Java in common locations, so manual JAVA_HOME setup is usually not needed.

3. **Run the feature transformation:**
   ```bash
   # Basic usage (uses .env and config.py settings)
   python src/features/build_features.py

   # Or with specific parameters
   python src/features/build_features.py --input_csv "path/to/your/data.csv" --output_parquet "output/features.parquet"

   # Enable deduplication
   python src/features/build_features.py --dedupe
   ```

## Configuration

The script uses this precedence: **CLI arguments > .env file > config.py > defaults**

### Option 1: Use .env file (recommended)
Edit `.env` file:
```bash
INPUT_CSV=data/raw/your-dataset.csv
OUTPUT_PARQUET=data/processed/features.parquet
DEDUPE=true
TIMEZONE=UTC
```

### Option 2: Command line arguments
```bash
python src/features/build_features.py \
  --input_csv "data/raw/sightings.csv" \
  --output_parquet "data/processed/features.parquet" \
  --dedupe
```

### Option 3: config.py defaults
The script will fall back to `config.py` settings if available.

## Output

The script transforms the `seen_at` timestamp column into:
- Cyclic time encodings (hour_sin/cos, dow_sin/cos, month_sin/cos)
- Time buckets (hour_bucket, daypart, season)
- Risk indicators (is_night, is_high_risk_hours, is_weekend)
- Temporal features (hour_of_week, date)

Output is saved as Parquet format for efficient downstream processing.

## Testing & Verification

### Run Tests
```bash
# Run unit tests
make test
# or
python tests/test_features.py

# Run feature verification (saves report)
make verify
# or
python verify_features.py

# Run all checks
make check
```

### Test Coverage
The test suite verifies:
- ✅ Cyclic time encodings (hour_sin/cos, dow_sin/cos)
- ✅ Weekend detection (Sunday=0, Saturday=6)
- ✅ Hour bucket calculation (6 buckets of 4 hours each)
- ✅ Night hour detection (≤5 AM or ≥10 PM)
- ✅ High-risk hour detection (2-5 AM)

### Verification Reports (CSV format)
Running `make verify` generates multiple CSV files in `reports/`:
- `sample_features.csv` - Sample transformed records
- `weekend_distribution.csv` - Weekend vs weekday breakdown
- `hour_bucket_distribution.csv` - Time bucket analysis
- `risk_hours_summary.csv` - Night and high-risk hour statistics
- `verification_summary.csv` - Pass/fail status for all tests

CSV format makes it easy to import into Excel, Power BI, or any analysis tool.

## Development

```bash
# Install dependencies
make install

# Run linting
make lint

# Clean up
make clean
```