# VCT Champions 2025 Match Prediction Model

A comprehensive machine learning model for predicting VALORANT Champions Tour (VCT) match outcomes using advanced statistical analysis and ensemble learning techniques.

## Features

- **Multi-Region Support**: Analyzes data from Americas, China, EMEA, and Pacific regions
- **Advanced ML Techniques**: Ensemble model combining Logistic Regression, Random Forest, and Gradient Boosting
- **Comprehensive Team Statistics**: Win rates, player performance metrics, recent form analysis
- **Head-to-Head Analysis**: Historical matchup data between teams
- **Interactive Interface**: Menu-driven system for predictions and data exploration
- **Performance Visualization**: Charts and graphs for team and regional analysis
- **Memory Optimization**: Efficient data handling with caching and memory management

## Requirements

```
pandas
numpy
scikit-learn
xgboost
seaborn
matplotlib
pickle
```

Install dependencies:
```bash
pip install pandas numpy scikit-learn xgboost seaborn matplotlib
```

## Data Structure

The model expects CSV data organized in folders with the following naming convention:
```
VCT 2025 {Region} {Stage}_csvs/
├── matches.csv
├── player_stats.csv
├── detailed_matches_maps.csv
├── detailed_matches_overview.csv
├── detailed_matches_player_stats.csv
├── performance_data.csv
├── agents_stats.csv
├── economy_data.csv
├── maps_stats.csv
└── event_info.csv
```

Supported regions: Americas, China, EMEA, Pacific
Supported stages: Kickoff, Stage 1, Stage 2

## Quick Start

1. **Set your data path**:
```python
DATA_PATH = r"C:\path\to\your\vct\data"
```

2. **Run the model**:
```python
python MLchamps_optimized.py
```

3. **Use the interactive menu** to:
   - Predict match outcomes
   - View team statistics
   - Explore regional performance
   - Visualize data

## Usage Examples

### Predicting a Match
```python
# Initialize predictor
predictor = VCTMultiRegionPredictor(DATA_PATH)

# Load data and train model
predictor.load_all_regional_data()
predictor.create_team_statistics()
predictor.create_head_to_head_matrix()
match_df = predictor.prepare_match_features()
predictor.train_model(match_df)

# Make prediction
result = predictor.predict_match("Sentinels", "LOUD")
print(f"Winner: {result['winner']}")
print(f"Confidence: {result['confidence']:.1%}")
```

### Viewing Team Statistics
```python
# List all teams
predictor.list_available_teams()

# Get detailed team stats
team_stats = predictor.team_stats["SEN"]
print(f"Win Rate: {team_stats['win_rate']:.1%}")
print(f"Average Rating: {team_stats['avg_rating']:.2f}")
```

### Saving/Loading Models
```python
# Save trained model
predictor.save_model("vct_model.pkl")

# Load model for later use
new_predictor = VCTMultiRegionPredictor(DATA_PATH)
new_predictor.load_model("vct_model.pkl")
```

## Model Features

### Team Statistics
- **Win Rate**: Overall match win percentage
- **Player Performance**: Average rating, ACS, K/D ratio, ADR, KAST
- **Recent Form**: Performance in last 5 matches
- **Experience**: Total matches played
- **Form Consistency**: Stability of recent performance

### Prediction Features
- Team performance differentials
- Head-to-head historical data
- Recent form analysis
- Regional performance factors
- Experience and consistency metrics

### Model Architecture
- **Ensemble Approach**: Combines multiple algorithms for improved accuracy
- **Feature Selection**: Automated selection of most predictive features
- **Hyperparameter Optimization**: Grid search for optimal model parameters
- **Cross-Validation**: Robust model evaluation with stratified k-fold

## Interactive Menu Options

1. **Predict Single Match**: Get predictions for any team matchup
2. **Show Top Teams by Region**: Rankings and performance metrics
3. **List All Available Teams**: Complete team roster by region
4. **Show Team Statistics**: Detailed individual team analysis
5. **Visualize Team Performance**: Charts and performance graphs
6. **Visualize Regional Performance**: Regional comparison analysis

## Model Performance

The ensemble model typically achieves:
- **Accuracy**: 70-80% on test data
- **AUC Score**: 0.75-0.85
- **Feature Importance**: Automated ranking of predictive factors

Top predictive features usually include:
1. Win rate differential
2. Recent form comparison
3. Average player rating difference
4. Head-to-head advantage
5. Performance score differential

## Data Processing Features

### Team Name Normalization
- Automatic handling of team name variations
- Fuzzy string matching for team identification
- Comprehensive team name mapping

### Multi-Source Data Integration
- Combines data from multiple tournaments
- Handles different data formats and structures
- Consolidates regional and international events

### Memory Management
- Efficient data loading with parallel processing
- Caching for frequently accessed computations
- Memory usage monitoring and optimization

## Visualization Features

### Team Performance Charts
- Win/loss pie charts
- Recent form bar graphs
- Performance metrics radar charts
- Experience vs. win rate scatter plots

### Regional Analysis
- Team ranking comparisons
- Performance metrics heatmaps
- Regional tournament analysis

## Configuration

### Team Name Mapping
The model includes comprehensive team name mappings for:
- Full team names to abbreviations
- Common name variations
- Regional naming differences

### Model Parameters
Key configurable parameters:
- Cross-validation folds
- Feature selection methods
- Ensemble model weights
- Memory optimization settings

## Troubleshooting

### Common Issues

**Team not found error**:
- Check team name spelling
- Use `list_available_teams()` to see valid names
- The model suggests similar team names automatically

**Memory issues**:
- Use `optimize_memory_usage()` function
- Clear cache with `clear_cache()`
- Reduce data sources if needed

**Data loading errors**:
- Verify CSV file structure
- Check file paths and permissions
- Ensure all required columns are present

### Performance Optimization

1. **Memory Usage**: Monitor with `get_memory_usage()`
2. **Cache Management**: Regular cache clearing for long sessions
3. **Parallel Processing**: Configurable worker threads for data loading
4. **Feature Selection**: Reduces dimensionality for faster training

## Contributing

To contribute to this project:
1. Ensure data quality and consistency
2. Add comprehensive test cases
3. Document new features thoroughly
4. Follow existing code structure and naming conventions

## License

This project is for educational and research purposes. Please respect VCT data usage terms and conditions.

## Disclaimer

This model is for entertainment and analysis purposes only. Match predictions are based on historical data and statistical analysis, and actual match outcomes may vary due to numerous unpredictable factors including player performance on the day, team strategies, and meta changes.
