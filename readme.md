# 1. Go to your project folder
cd ~/Desktop/github_folder/F1_WDC25

# 2. Activate the virtual environment
source venv/bin/activate

# 3. Run the full pipeline
python3 script_A_build_params.py
python3 script_B_monte_carlo.py
python3 script_C_generate_report.py
