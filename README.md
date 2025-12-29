# � Salarly Prediction System

Enterprise-grade ML system for predicting annual salaries with **95.19% accuracy**.

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download spaCy model
python -m spacy download en_core_web_sm

# Run the application
streamlit run app_professional.py
```

Access at: **http://localhost:8501**

## ✨ Key Features

- **95.19% Accuracy** - Industry-leading prediction performance
- **Resume Upload** - Automatic feature extraction from PDF resumes
- **ML-Powered Parsing** - spaCy NLP for intelligent data extraction
- **Interactive UI** - Professional dark-themed interface with animations
- **6 Visualizations** - Comprehensive analytics and insights
- **Data Insights Tab** - 10+ interactive charts exploring training data relationships
- **Manual Corrections** - Review and adjust extracted data
- **Confidence Scoring** - Transparency in extraction quality

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| **R² Score** | 0.9519 (95.19%) |
| **RMSE** | $11,850 |
| **MAE** | $5,369 |
| **MAPE** | 5.8% |
| **Training Samples** | 6,700+ |
| **Features** | 20 engineered |

## 🎯 How It Works

1. **Upload Resume** - Upload your PDF resume
2. **Auto-Extract** - AI extracts years of experience, education, skills, etc.
3. **Review & Correct** - Verify extracted data and make corrections
4. **Get Prediction** - Receive instant salary prediction
5. **Explore Analytics** - View 6 interactive charts and insights

## 🛠️ Technology Stack

- **ML Framework**: XGBoost (Gradient Boosting)
- **NLP**: spaCy (en_core_web_sm)
- **Web Framework**: Streamlit
- **Visualization**: Plotly
- **Data Processing**: Pandas, NumPy

## 📁 Project Structure

```
salary-prediction-system/
├── app_professional.py              # Main Streamlit application
├── resume_parser.py                 # Resume parsing engine (spaCy + Regex)
├── advanced_feature_engineering.py  # Feature engineering functions
├── train_final_model.py             # Model training script
├── load_54k_dataset.py              # Data loading utilities
├── requirements.txt                 # Python dependencies
├── PROJECT_DOCUMENTATION.md         # Complete A-Z documentation
├── models/
│   └── production_model.pkl         # Trained XGBoost model
└── data/
    └── 54k_resume_dataset.csv       # Training dataset
```

## 📖 Complete Documentation

For comprehensive A-Z documentation including:
- Data loading and preparation
- Feature engineering details
- Model training process
- Deployment guide
- Resume parser architecture
- UI/UX design system
- Technical architecture

**👉 See [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)**

## 🎨 User Interface

### Dashboard Tab
- System overview with key metrics
- Model performance visualization
- Quick start guide

### Prediction Tab
- PDF resume upload
- Automatic feature extraction
- Manual correction capability
- Salary prediction with breakdown
- Career recommendations

### Analytics Tab
- 6 interactive charts:
  - Salary Factors Breakdown
  - Market Comparison
  - Career Trajectory
  - Profile Strength Radar
  - Market Percentiles
  - 5-Year Growth Projection

### Data Insights Tab
- 10+ interactive visualizations from training data:
  - Experience vs Salary (scatter with trendline)
  - Education Level vs Salary (bar chart with error bars)
  - Top 10 Job Titles by Average Salary
  - Salary Distribution by Gender (box plots)
  - Age vs Salary (scatter with trendline)
  - Feature Correlation Heatmap
  - Salary Distribution Histogram
  - Experience vs Salary by Education Level
  - Statistical summaries for salary and experience
  - Real-time metrics from 6,700+ training samples

## 🔍 Resume Parser

### Dual Parsing Strategy
1. **Primary**: spaCy ML-based extraction (87.5% accuracy)
2. **Fallback**: Regex pattern matching (75% accuracy)

### Supported Formats
- Date ranges: "2018 - 2023", "2018 to 2023", "01/2018 - 12/2023"
- Experience statements: "5 years of experience", "5+ years"
- Education: Bachelor's, Master's, PhD, etc.
- Skills: 135+ technical skills database
- Job levels: Junior, Mid-Level, Senior, Manager, Executive

## 📦 Dependencies

```txt
streamlit==1.28.0
pandas==2.0.3
numpy==1.24.3
scikit-learn==1.3.0
xgboost==2.0.0
plotly==5.17.0
spacy==3.6.1
PyPDF2==3.0.1
joblib==1.3.2
```

## 🎯 Model Details

### Algorithm
XGBoost (Extreme Gradient Boosting) with optimized hyperparameters

### Features (20 total)
- **Core**: Years of Experience, Education Level, Age, Gender
- **Job Levels**: Junior, Mid-Level, Senior, Manager, Executive
- **Categories**: Tech, Sales, Marketing, HR
- **Engineered**: experience², experience×education, age/experience ratio, etc.

### Training
- **Dataset**: 6,700+ verified records from 54K Resume Dataset
- **Split**: 85% training, 15% testing
- **Validation**: 5-fold cross-validation
- **Training Time**: ~45 seconds

## 🚀 Usage Example

```python
# 1. Upload resume PDF
# 2. System extracts:
#    - Years of Experience: 5
#    - Education: Bachelor's (Level 3)
#    - Job Level: Mid-Level
#    - Category: Technology/IT

# 3. Generate prediction
# Result: $85,000 annual salary
#         $7,083 monthly
#         $41 hourly

# 4. View analytics
# - Compare with market percentiles
# - See 5-year growth projection
# - Analyze salary factors
```

## 🎨 Visual Design

- **Theme**: Professional dark mode
- **Colors**: Deep slate with blue accents
- **Animations**: Smooth transitions and hover effects
- **Typography**: Inter font family
- **Charts**: Interactive Plotly visualizations

## 🔧 Configuration

Edit `PARSER_CONFIG` in `app_professional.py`:

```python
PARSER_CONFIG = {
    'use_spacy': True,                    # Enable ML extraction
    'show_confidence': True,              # Display confidence scores
    'highlight_low_confidence': True,     # Warn on low confidence
    'low_confidence_threshold': 0.7       # Warning threshold
}
```

## 📊 Performance Benchmarks

- **Parsing Speed**: 0.3-0.6 seconds per resume
- **Prediction Speed**: < 0.1 seconds
- **Model Size**: 2.3 MB
- **Memory Usage**: ~200 MB
- **Concurrent Users**: Supports multiple users

## 🎓 Use Cases

1. **Job Seekers** - Estimate market value
2. **HR Professionals** - Benchmark salaries
3. **Recruiters** - Quick salary assessments
4. **Career Counselors** - Advise clients
5. **Researchers** - Salary trend analysis

## 🔒 Privacy & Security

- **No Data Storage**: Resumes are processed in memory only
- **No Tracking**: No user data collection
- **Local Processing**: All computation happens locally
- **Secure**: No external API calls for sensitive data

## 📝 Version

**Current Version**: 2.1 (Production Ready)

### Recent Updates
- ✅ Refined visual design with professional color palette
- ✅ Added Mid-Level job flag
- ✅ Updated default values (age=22, gender=male, category=tech)
- ✅ Improved typography and spacing
- ✅ Enhanced metric chips with icons
- ✅ Comprehensive documentation

## 🤝 Contributing

This is an educational project. For improvements:
1. Review the code
2. Test thoroughly
3. Document changes
4. Follow existing code style

## 📄 License

Educational/Research use. Dataset from 54K Resume Dataset.

## 🙏 Acknowledgments

- **Dataset**: 54K Resume Dataset
- **ML Framework**: XGBoost team
- **NLP**: spaCy team
- **UI Framework**: Streamlit team
- **Visualization**: Plotly team

---

**For complete documentation, see [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)**

**Last Updated**: November 23, 2024 | **Status**: Production Ready ✓
