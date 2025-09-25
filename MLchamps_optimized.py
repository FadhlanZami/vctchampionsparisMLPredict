# VCT Champions 2025 Match Prediction Model - OPTIMIZED ML PERFORMANCE
# Enhanced with advanced ML techniques and optimized hyperparameters
import pandas as pd
import numpy as np
import os
from functools import lru_cache
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
import xgboost as xgb
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
from collections import Counter
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import pickle
warnings.filterwarnings('ignore')


class VCTMultiRegionPredictor:
    def __init__(self, data_path):
        self.data_path = data_path
        self.regions = ['Americas', 'China', 'EMEA', 'Pacific']
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.all_data = {}
        self.team_stats = {}
        self.h2h_matrix = {}
        self.team_name_mapping = {}
        self.data_sources = []
        self.feature_importance_df = None
        self.selected_features = None
        self._cache = {}  # Cache for computed values
        
    def create_team_name_mapping(self):
        """Enhanced team name mapping with more comprehensive coverage"""
        print("Creating enhanced team name mapping...")
        
        # Base mappings - updated with short codes found in the data
        name_mappings = {
            # Americas
            'Evil Geniuses': 'EG', 'LOUD': 'LOUD', 'MIBR': 'MIBR', '100 Thieves': '100T',
            'Cloud9': 'C9', 'G2 Esports': 'G2', 'Sentinels': 'SEN',
            'NRG Esports': 'NRG', 'FURIA': 'FUR',
            'LEVIATÁN': 'LEV', 'KRÜ Esports': 'KRU', '2Game Esports': '2G',
            # China
            'TYLOO': 'TYL', 'Titan Esports Club': 'TEC', 'Xi Lai Gaming': 'XLG',
            'EDward Gaming': 'EDG', 'Guangzhou Huadu Bilibili Gaming(Bilibili Gaming)': 'BLG',
            'JD Gaming': 'JDG', 'NOVA Esports': 'NOVA',
            'Wolves Esports': 'WOL', 'Dragon Ranger Gaming': 'DRG',
            'Trace Esports': 'TE', 'All Gamers': 'AG', 'FunPlus Phoenix': 'FPX',
            # EMEA  
            'BBL Esports': 'BBL', 'GIANTX': 'GX', 'Karmine Corp': 'KC',
            'Natus Vincere': 'NAVI', 'Team Liquid': 'TL',
            'Team Heretics': 'TH', 'Team Vitality': 'VIT',
            'Apeks': 'APK', 'FNATIC': 'FNC',
            'Gentle Mates': 'GM', 'KOI': 'KOI', 'FUT Esports': 'FUT',
            # Pacific
            'BOOM Esports': 'BOOM', 'T1': 'T1', 'ZETA DIVISION': 'ZETA',
            'DetonationFocusMe': 'DFM', 'Paper Rex': 'PRX', 'DRX': 'DRX',
            'Rex Regum Qeon': 'RRQ', 'TALON': 'TLN',
            'Nongshim RedForce': 'NS', 'Team Secret': 'TS',
            'GenG': 'GEN', 'Global Esports': 'GE'
        }
        
        # Add reverse mappings
        for full_name, short_name in name_mappings.items():
            self.team_name_mapping[full_name] = short_name
            self.team_name_mapping[short_name] = short_name
        
        # Add common variations
        variations = {
            'C9': ['Cloud9', 'Cloud 9'],
            'G2': ['G2 Esports', 'G2 Esport'],
            'SEN': ['Sentinels', 'Sentinel'],
            '100T': ['100 Thieves', '100 Thieve'],
            'NRG': ['NRG Esports', 'NRG Esport'],
            'FUR': ['FURIA', 'FURIA Esports'],
            'LEV': ['LEVIATÁN', 'LEVITAN', 'LEVIATAN'],
            'LOUD': ['LOUD', 'Loud'],
            'EG': ['Evil Geniuses', 'Evil Genius'],
            'KRU': ['KRÜ Esports', 'KRU Esport', 'KRÜ'],
            'MIBR': ['MIBR', 'Made in Brazil'],
            'EDG': ['EDward Gaming', 'EDG'],
            'BLG': ['Bilibili Gaming', 'BLG', 'Guangzhou Huadu Bilibili Gaming'],
            'JDG': ['JD Gaming', 'JDG'],
            'TYL': ['TYLOO', 'TYL'],
            'NOVA': ['NOVA Esports', 'NOVA'],
            'TEC': ['Titan Esports Club', 'TEC'],
            'XLG': ['Xi Lai Gaming', 'XLG'],
            'WOL': ['Wolves Esports', 'WOL', 'Wolves'],
            'DRG': ['Dragon Ranger Gaming', 'DRG'],
            'TE': ['Trace Esports', 'TE'],
            'AG': ['All Gamers', 'AG'],
            'FPX': ['FunPlus Phoenix', 'FPX'],
            'NAVI': ['Natus Vincere', 'NAVI', 'NaVi'],
            'TL': ['Team Liquid', 'TL'],
            'KC': ['Karmine Corp', 'KC'],
            'TH': ['Team Heretics', 'TH'],
            'VIT': ['Team Vitality', 'VIT'],
            'GX': ['GIANTX', 'GX'],
            'APK': ['Apeks', 'APK'],
            'FNC': ['FNATIC', 'FNC', 'Fnatic'],
            'BBL': ['BBL Esports', 'BBL'],
            'GM': ['Gentle Mates', 'GM'],
            'KOI': ['KOI', 'KOI Esports'],
            'FUT': ['FUT Esports', 'FUT'],
            'DFM': ['DetonationFocusMe', 'DFM'],
            'PRX': ['Paper Rex', 'PRX'],
            'DRX': ['DRX', 'DRX Esports'],
            'RRQ': ['Rex Regum Qeon', 'RRQ'],
            'T1': ['T1', 'T1 Esports'],
            'TLN': ['TALON', 'TLN'],
            'NS': ['Nongshim RedForce', 'NS', 'RedForce'],
            'TS': ['Team Secret', 'TS'],
            'BOOM': ['BOOM Esports', 'BOOM'],
            'ZETA': ['ZETA DIVISION', 'ZETA'],
            'GEN': ['GenG', 'GEN'],
            'GE': ['Global Esports', 'GE']
        }
        
        for short_name, full_names in variations.items():
            for full_name in full_names:
                self.team_name_mapping[full_name] = short_name
        
        return self.team_name_mapping
    
    @lru_cache(maxsize=128)
    def string_similarity(self, s1, s2):
        """
        Calculate similarity between two strings (0-100)
        Uses a combination of character and word similarity
        """
        s1 = s1.lower()
        s2 = s2.lower()
        
        # Exact match
        if s1 == s2:
            return 100
        
        # Check if one string contains the other
        if s1 in s2:
            return 95
        if s2 in s1:
            return 95
        
        # Calculate character similarity
        s1_chars = set(s1)
        s2_chars = set(s2)
        common_chars = s1_chars.intersection(s2_chars)
        total_chars = s1_chars.union(s2_chars)
        
        if len(total_chars) > 0:
            char_similarity = len(common_chars) / len(total_chars) * 100
        else:
            char_similarity = 0
        
        # Calculate word similarity
        s1_words = set(s1.split())
        s2_words = set(s2.split())
        common_words = s1_words.intersection(s2_words)
        total_words = s1_words.union(s2_words)
        
        if len(total_words) > 0:
            word_similarity = len(common_words) / len(total_words) * 100
        else:
            word_similarity = 0
        
        # Combine similarities with more weight on word similarity
        return (char_similarity * 0.4 + word_similarity * 0.6)
    
    @lru_cache(maxsize=256)
    def find_best_match(self, query, choices, threshold=70):
        """
        Find the best match for a query string from a list of choices
        Returns the best match if similarity is above threshold, otherwise None
        """
        best_match = None
        best_score = 0
        
        for choice in choices:
            score = self.string_similarity(query, choice)
            if score > best_score:
                best_score = score
                best_match = choice
        
        if best_score >= threshold:
            return best_match
        return None
    
    def normalize_team_name(self, team_name):
        """Normalize team name using mapping and string similarity"""
        if pd.isna(team_name):
            return None
            
        # Direct mapping
        if team_name in self.team_name_mapping:
            return self.team_name_mapping[team_name]
        
        # Try to find best match using string similarity
        all_teams = tuple(self.team_name_mapping.keys())  # Convert to tuple for hashability
        best_match = self.find_best_match(team_name, all_teams, threshold=75)
        
        if best_match:
            return self.team_name_mapping[best_match]
        
        # Return original if no good match found
        return team_name
    
    def get_all_data_sources(self):
        """Get all available data sources including different stages and Masters events"""
        print("Scanning for all available data sources...")
        
        data_sources = []
        
        # Regional data (Kickoff, Stage 1, Stage 2)
        stages = ['Kickoff', 'Stage 1', 'Stage 2']
        
        for region in self.regions:
            for stage in stages:
                folder_name = f'VCT 2025 {region} {stage}_csvs'
                folder_path = os.path.join(self.data_path, folder_name)
                
                if os.path.exists(folder_path):
                    data_sources.append({
                        'type': 'regional',
                        'region': region,
                        'stage': stage,
                        'folder_name': folder_name,
                        'path': folder_path
                    })
                    print(f"  Found: {folder_name}")
        
        # Masters events and Champions
        special_events = []
        for item in os.listdir(self.data_path):
            if ('Masters' in item or 'Champions' in item or 'VCT_2025_Data' in item) and os.path.isdir(os.path.join(self.data_path, item)):
                special_path = os.path.join(self.data_path, item)
                special_events.append({
                    'type': 'special',
                    'region': 'International',
                    'stage': item,
                    'folder_name': item,
                    'path': special_path
                })
                print(f"  Found: {item}")
        
        data_sources.extend(special_events)
        
        print(f"Total data sources found: {len(data_sources)}")
        self.data_sources = data_sources
        return data_sources
    
    def load_single_csv(self, file_info):
        """Load a single CSV file with error handling"""
        csv_file, source = file_info
        file_path = os.path.join(source['path'], csv_file)
        if os.path.exists(file_path):
            try:
                df = pd.read_csv(file_path)
                df['source_region'] = source['region']
                df['source_stage'] = source['stage']
                df['source_type'] = source['type']
                return csv_file.replace('.csv', ''), df, True, f"  ✓ {csv_file}: {len(df)} rows"
            except Exception as e:
                return csv_file.replace('.csv', ''), None, False, f"  ✗ Error loading {csv_file}: {e}"
        return csv_file.replace('.csv', ''), None, False, f"  ✗ File not found: {csv_file}"

    def load_all_regional_data(self):
        """Enhanced data loading with all available sources"""
        print("Loading enhanced data from ALL available sources...")
        
        data_sources = self.get_all_data_sources()
        
        # Use ThreadPoolExecutor for parallel loading
        max_workers = min(8, (mp.cpu_count() or 1) + 4)  # Limit workers to prevent resource exhaustion
        
        for source in data_sources:
            source_key = f"{source['region']}_{source['stage']}"
            print(f"\nLoading {source_key}...")
            source_data = {}
            
            # Load all relevant CSV files
            csv_files = [
                'matches.csv', 'player_stats.csv', 'detailed_matches_maps.csv',
                'detailed_matches_overview.csv', 'detailed_matches_player_stats.csv',
                'performance_data.csv', 'agents_stats.csv', 'economy_data.csv',
                'maps_stats.csv', 'event_info.csv'
            ]
            
            # Prepare file info for parallel processing
            file_info_list = [(csv_file, source) for csv_file in csv_files]
            
            # Load files in parallel
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                results = list(executor.map(self.load_single_csv, file_info_list))
            
            # Process results
            for data_type, df, success, message in results:
                print(message)
                if success:
                    source_data[data_type] = df
            
            self.all_data[source_key] = source_data
        
        # Consolidate data by combining similar sources
        self.consolidate_data()
        
        return self.all_data
    
    def consolidate_data(self):
        """Consolidate data from multiple sources for better analysis"""
        print("\nConsolidating data from multiple sources...")
        
        consolidated_data = {}
        
        # Group by region for regional analysis
        region_consolidated = {}
        for region in self.regions:
            region_consolidated[region] = {
                'matches': [],
                'player_stats': [],
                'detailed_matches_maps': [],
                'detailed_matches_overview': [],
                'detailed_matches_player_stats': [],
                'performance_data': [],
                'agents_stats': [],
                'economy_data': [],
                'maps_stats': []
            }
        
        # Add international data
        region_consolidated['International'] = {
            'matches': [],
            'player_stats': [],
            'detailed_matches_maps': [],
            'detailed_matches_overview': [],
            'detailed_matches_player_stats': [],
            'performance_data': [],
            'agents_stats': [],
            'economy_data': [],
            'maps_stats': []
        }
        
        # Consolidate all data
        for source_key, source_data in self.all_data.items():
            # Extract region from source_key
            region = source_key.split('_')[0]
            
            if region in region_consolidated:
                for data_type, df in source_data.items():
                    if data_type in region_consolidated[region] and isinstance(df, pd.DataFrame):
                        region_consolidated[region][data_type].append(df)
        
        # Combine DataFrames
        for region, data_dict in region_consolidated.items():
            region_consolidated[region] = {}
            for data_type, df_list in data_dict.items():
                if df_list:
                    try:
                        combined_df = pd.concat(df_list, ignore_index=True)
                        region_consolidated[region][data_type] = combined_df
                        print(f"  {region} {data_type}: {len(combined_df)} total rows")
                    except Exception as e:
                        print(f"  Error combining {region} {data_type}: {e}")
        
        # Update all_data with consolidated version
        self.all_data = region_consolidated
        
        return self.all_data
    
    def create_team_statistics(self):
        """
        Create comprehensive team statistics with proper name mapping
        """
        print("Creating comprehensive team statistics...")
        
        team_stats = {}
        
        for region, data in self.all_data.items():
            if 'matches' not in data or 'player_stats' not in data:
                continue
                
            matches_df = data['matches']
            player_stats_df = data['player_stats']
            
            print(f"Processing {region} region...")
            
            # Normalize team names in matches using vectorized operations
            if 'team1' in matches_df.columns:
                matches_df['team1_normalized'] = matches_df['team1'].apply(self.normalize_team_name)
            if 'team2' in matches_df.columns:
                matches_df['team2_normalized'] = matches_df['team2'].apply(self.normalize_team_name)
            if 'winner' in matches_df.columns:
                matches_df['winner_normalized'] = matches_df['winner'].apply(self.normalize_team_name)
            
            # Get unique teams from both sources
            match_teams = set()
            if 'team1_normalized' in matches_df.columns and 'team2_normalized' in matches_df.columns:
                # Use vectorized operations to get unique values
                team1_teams = matches_df['team1_normalized'].dropna().unique()
                team2_teams = matches_df['team2_normalized'].dropna().unique()
                match_teams.update(team1_teams)
                match_teams.update(team2_teams)
            
            player_teams = set()
            if 'team' in player_stats_df.columns:
                player_teams.update(player_stats_df['team'].dropna().unique())
            
            print(f"  Match teams: {sorted(list(match_teams))[:5]}...")
            print(f"  Player teams: {sorted(list(player_teams))[:5]}...")
            
            # Process each team from matches
            for team_name in match_teams:
                # Initialize team stats
                if team_name not in team_stats:
                    team_stats[team_name] = {
                        'region': region,
                        'full_name': team_name,  # Will be updated if we find a full name
                        'short_name': team_name,
                        'total_matches': 0,
                        'wins': 0,
                        'losses': 0,
                        'total_rounds_won': 0,
                        'total_rounds_lost': 0,
                        'avg_rating': 0,
                        'avg_acs': 0,
                        'avg_kd_ratio': 0,
                        'avg_adr': 0,
                        'avg_kast': 0,
                        'recent_form': [],
                        'win_rate': 0,
                        'recent_form_score': 0,
                        'map_stats': {},
                        'agent_stats': {}
                    }
                
                # Calculate match statistics using vectorized operations
                team_matches = matches_df[
                    (matches_df['team1_normalized'] == team_name) | 
                    (matches_df['team2_normalized'] == team_name)
                ]
                
                # Get original team names for full_name - FIXED
                original_names = []
                team1_matches = team_matches[team_matches['team1_normalized'] == team_name]
                team2_matches = team_matches[team_matches['team2_normalized'] == team_name]
                
                if not team1_matches.empty:
                    original_names.extend(team1_matches['team1'].dropna().tolist())
                if not team2_matches.empty:
                    original_names.extend(team2_matches['team2'].dropna().tolist())
                
                # Use the most common original name as full_name
                if original_names:
                    # Count occurrences of each name
                    name_counts = Counter(original_names)
                    # Get the most common name
                    most_common_name = name_counts.most_common(1)[0][0]
                    team_stats[team_name]['full_name'] = most_common_name
                
                # Calculate wins and losses using vectorized operations
                team_stats[team_name]['total_matches'] += len(team_matches)
                
                # Determine wins using vectorized operations
                wins_as_team1 = team1_matches['winner_normalized'] == team_name
                wins_as_team2 = team2_matches['winner_normalized'] == team_name
                
                wins_count = wins_as_team1.sum() + wins_as_team2.sum()
                losses_count = len(team_matches) - wins_count
                
                team_stats[team_name]['wins'] += wins_count
                team_stats[team_name]['losses'] += losses_count
                
                # Build recent form using vectorized operations
                recent_form = []
                for _, match in team_matches.tail(5).iterrows():  # Last 5 matches
                    if 'winner_normalized' in match and pd.notna(match['winner_normalized']):
                        if match['winner_normalized'] == team_name:
                            recent_form.append(1)
                        else:
                            recent_form.append(0)
                    elif 'score1' in match and 'score2' in match:
                        # Fallback to score comparison
                        team1_score = match['score1'] if pd.notna(match['score1']) else 0
                        team2_score = match['score2'] if pd.notna(match['score2']) else 0
                        
                        if match['team1_normalized'] == team_name:
                            recent_form.append(1 if team1_score > team2_score else 0)
                        else:
                            recent_form.append(1 if team2_score > team1_score else 0)
                
                team_stats[team_name]['recent_form'] = recent_form
                
                # Calculate player statistics using vectorized operations
                team_players = player_stats_df[player_stats_df['team'] == team_name]
                
                if len(team_players) > 0:
                    # Calculate averages with proper error handling using vectorized operations
                    if 'rating' in team_players.columns:
                        ratings = pd.to_numeric(team_players['rating'], errors='coerce')
                        team_stats[team_name]['avg_rating'] = ratings.mean() if not ratings.isna().all() else 0
                    
                    if 'acs' in team_players.columns:
                        acs = pd.to_numeric(team_players['acs'], errors='coerce')
                        team_stats[team_name]['avg_acs'] = acs.mean() if not acs.isna().all() else 0
                    
                    if 'kd_ratio' in team_players.columns:
                        kd = pd.to_numeric(team_players['kd_ratio'], errors='coerce')
                        team_stats[team_name]['avg_kd_ratio'] = kd.mean() if not kd.isna().all() else 0
                    
                    if 'adr' in team_players.columns:
                        adr = pd.to_numeric(team_players['adr'], errors='coerce')
                        team_stats[team_name]['avg_adr'] = adr.mean() if not adr.isna().all() else 0
                    
                    if 'kast' in team_players.columns:
                        # Handle percentage format
                        kast_clean = team_players['kast'].astype(str).str.rstrip('%').replace('', '0')
                        kast_numeric = pd.to_numeric(kast_clean, errors='coerce') / 100
                        team_stats[team_name]['avg_kast'] = kast_numeric.mean() if not kast_numeric.isna().all() else 0
                
                # Calculate derived statistics
                total_matches = team_stats[team_name]['total_matches']
                if total_matches > 0:
                    team_stats[team_name]['win_rate'] = team_stats[team_name]['wins'] / total_matches
                    team_stats[team_name]['recent_form_score'] = (
                        np.mean(team_stats[team_name]['recent_form']) 
                        if team_stats[team_name]['recent_form'] else 0
                    )
        
        print(f"Created statistics for {len(team_stats)} teams")
        self.team_stats = team_stats
        return team_stats
    
    def create_head_to_head_matrix(self):
        """
        Create head-to-head matrix between teams
        """
        print("Creating head-to-head matrix...")
        
        h2h_matrix = {}
        
        for region, data in self.all_data.items():
            if 'matches' not in data:
                continue
                
            matches_df = data['matches']
            
            # Normalize team names if not already done
            if 'team1_normalized' not in matches_df.columns:
                matches_df['team1_normalized'] = matches_df['team1'].apply(self.normalize_team_name)
            if 'team2_normalized' not in matches_df.columns:
                matches_df['team2_normalized'] = matches_df['team2'].apply(self.normalize_team_name)
            if 'winner_normalized' not in matches_df.columns:
                matches_df['winner_normalized'] = matches_df['winner'].apply(self.normalize_team_name)
            
            for _, match in matches_df.iterrows():
                team1 = match.get('team1_normalized')
                team2 = match.get('team2_normalized')
                winner = match.get('winner_normalized')
                
                if pd.isna(team1) or pd.isna(team2) or pd.isna(winner):
                    continue
                
                # Initialize matrix entries
                if team1 not in h2h_matrix:
                    h2h_matrix[team1] = {}
                if team2 not in h2h_matrix:
                    h2h_matrix[team2] = {}
                if team2 not in h2h_matrix[team1]:
                    h2h_matrix[team1][team2] = {'wins': 0, 'losses': 0}
                if team1 not in h2h_matrix[team2]:
                    h2h_matrix[team2][team1] = {'wins': 0, 'losses': 0}
                
                # Record result
                if winner == team1:
                    h2h_matrix[team1][team2]['wins'] += 1
                    h2h_matrix[team2][team1]['losses'] += 1
                elif winner == team2:
                    h2h_matrix[team2][team1]['wins'] += 1
                    h2h_matrix[team1][team2]['losses'] += 1
        
        self.h2h_matrix = h2h_matrix
        return h2h_matrix
    
    def prepare_match_features(self):
        """
        Prepare features for training from actual match data with enhanced features
        """
        print("Preparing match features from real match data...")
        
        matches_for_training = []
        
        for region, data in self.all_data.items():
            if 'matches' not in data:
                continue
                
            matches_df = data['matches']
            
            # Normalize team names if not already done
            if 'team1_normalized' not in matches_df.columns:
                matches_df['team1_normalized'] = matches_df['team1'].apply(self.normalize_team_name)
            if 'team2_normalized' not in matches_df.columns:
                matches_df['team2_normalized'] = matches_df['team2'].apply(self.normalize_team_name)
            if 'winner_normalized' not in matches_df.columns:
                matches_df['winner_normalized'] = matches_df['winner'].apply(self.normalize_team_name)
            
            # Filter valid matches
            valid_matches = matches_df[
                matches_df['team1_normalized'].notna() & 
                matches_df['team2_normalized'].notna() & 
                matches_df['winner_normalized'].notna() &
                matches_df['team1_normalized'].isin(self.team_stats.keys()) &
                matches_df['team2_normalized'].isin(self.team_stats.keys())
            ]
            
            if len(valid_matches) == 0:
                continue
            
            # Vectorized feature calculation
            team1_stats = valid_matches['team1_normalized'].map(self.team_stats)
            team2_stats = valid_matches['team2_normalized'].map(self.team_stats)
            
            # Extract individual stats using vectorized operations
            team1_win_rate = team1_stats.apply(lambda x: x['win_rate'] if x else 0)
            team2_win_rate = team2_stats.apply(lambda x: x['win_rate'] if x else 0)
            team1_avg_rating = team1_stats.apply(lambda x: x['avg_rating'] if x else 0)
            team2_avg_rating = team2_stats.apply(lambda x: x['avg_rating'] if x else 0)
            team1_avg_acs = team1_stats.apply(lambda x: x['avg_acs'] if x else 0)
            team2_avg_acs = team2_stats.apply(lambda x: x['avg_acs'] if x else 0)
            team1_avg_kd = team1_stats.apply(lambda x: x['avg_kd_ratio'] if x else 0)
            team2_avg_kd = team2_stats.apply(lambda x: x['avg_kd_ratio'] if x else 0)
            team1_avg_adr = team1_stats.apply(lambda x: x['avg_adr'] if x else 0)
            team2_avg_adr = team2_stats.apply(lambda x: x['avg_adr'] if x else 0)
            team1_recent_form = team1_stats.apply(lambda x: x['recent_form_score'] if x else 0)
            team2_recent_form = team2_stats.apply(lambda x: x['recent_form_score'] if x else 0)
            team1_experience = team1_stats.apply(lambda x: x['total_matches'] if x else 0)
            team2_experience = team2_stats.apply(lambda x: x['total_matches'] if x else 0)
            
            # Calculate form consistency (standard deviation of recent form)
            team1_form_std = team1_stats.apply(lambda x: np.std(x['recent_form']) if x and len(x['recent_form']) > 1 else 0)
            team2_form_std = team2_stats.apply(lambda x: np.std(x['recent_form']) if x and len(x['recent_form']) > 1 else 0)
            
            # Calculate performance score (composite of all stats)
            team1_perf_score = (
                team1_avg_rating * 0.3 +
                team1_avg_acs / 300 * 0.25 +
                team1_avg_kd / 3 * 0.25 +
                team1_recent_form * 0.2
            )
            team2_perf_score = (
                team2_avg_rating * 0.3 +
                team2_avg_acs / 300 * 0.25 +
                team2_avg_kd / 3 * 0.25 +
                team2_recent_form * 0.2
            )
            
            # Calculate differences
            win_rate_diff = team1_win_rate - team2_win_rate
            rating_diff = team1_avg_rating - team2_avg_rating
            acs_diff = team1_avg_acs - team2_avg_acs
            kd_diff = team1_avg_kd - team2_avg_kd
            form_diff = team1_recent_form - team2_recent_form
            experience_diff = team1_experience - team2_experience
            performance_diff = team1_perf_score - team2_perf_score
            
            # Calculate head-to-head advantage with reduced weight
            h2h_advantage = pd.Series(0.0, index=valid_matches.index)
            
            for idx, match in valid_matches.iterrows():
                team1 = match['team1_normalized']
                team2 = match['team2_normalized']
                
                if team1 in self.h2h_matrix and team2 in self.h2h_matrix[team1]:
                    h2h_data = self.h2h_matrix[team1][team2]
                    total_h2h = h2h_data['wins'] + h2h_data['losses']
                    if total_h2h > 0:
                        h2h_value = h2h_data['wins'] / total_h2h - 0.5
                        # Reduce weight based on number of encounters (max 50% weight)
                        weight = min(1.0, total_h2h / 5.0) * 0.5
                        h2h_advantage.loc[idx] = h2h_value * weight
            
            # Create DataFrame with all features
            match_features_df = pd.DataFrame({
                'region': region,
                'team1': valid_matches['team1_normalized'].values,
                'team2': valid_matches['team2_normalized'].values,
                
                # Basic team stats
                'team1_win_rate': team1_win_rate.values,
                'team2_win_rate': team2_win_rate.values,
                'team1_avg_rating': team1_avg_rating.values,
                'team2_avg_rating': team2_avg_rating.values,
                'team1_avg_acs': team1_avg_acs.values,
                'team2_avg_acs': team2_avg_acs.values,
                'team1_avg_kd': team1_avg_kd.values,
                'team2_avg_kd': team2_avg_kd.values,
                'team1_avg_adr': team1_avg_adr.values,
                'team2_avg_adr': team2_avg_adr.values,
                'team1_recent_form': team1_recent_form.values,
                'team2_recent_form': team2_recent_form.values,
                
                # Enhanced features
                'team1_form_consistency': team1_form_std.values,
                'team2_form_consistency': team2_form_std.values,
                'team1_performance_score': team1_perf_score.values,
                'team2_performance_score': team2_perf_score.values,
                
                # Team experience
                'team1_experience': team1_experience.values,
                'team2_experience': team2_experience.values,
                
                # Differences
                'win_rate_diff': win_rate_diff.values,
                'rating_diff': rating_diff.values,
                'acs_diff': acs_diff.values,
                'kd_diff': kd_diff.values,
                'form_diff': form_diff.values,
                'experience_diff': experience_diff.values,
                'performance_diff': performance_diff.values,
                
                # Head-to-head advantage with reduced weight
                'h2h_advantage': h2h_advantage.values,
                
                # Target variables
                'winner': valid_matches['winner_normalized'].values,
                'team1_won': (valid_matches['winner_normalized'] == valid_matches['team1_normalized']).astype(int).values
            })
            
            matches_for_training.append(match_features_df)
        
        if matches_for_training:
            result_df = pd.concat(matches_for_training, ignore_index=True)
            print(f"Prepared {len(result_df)} matches for training")
            return result_df
        else:
            print("No valid matches found for training")
            return pd.DataFrame()
    
    def feature_selection(self, X, y):
        """
        Perform feature selection to improve model performance
        """
        print("Performing feature selection...")
        
        # Method 1: Univariate feature selection
        selector = SelectKBest(f_classif, k=min(15, X.shape[1]))
        X_new = selector.fit_transform(X, y)
        selected_features_univariate = X.columns[selector.get_support()].tolist()
        
        # Method 2: Recursive feature elimination
        rfe = RFE(estimator=RandomForestClassifier(n_estimators=100, random_state=42), 
                  n_features_to_select=min(15, X.shape[1]))
        rfe.fit(X, y)
        selected_features_rfe = X.columns[rfe.support_].tolist()
        
        # Combine both methods
        combined_features = list(set(selected_features_univariate + selected_features_rfe))
        
        print(f"Selected {len(combined_features)} features out of {X.shape[1]}")
        print(f"Features: {combined_features}")
        
        self.selected_features = combined_features
        return X[combined_features]
    
    def optimize_hyperparameters(self, X_train, y_train):
        """
        Optimize hyperparameters for the best models using RandomizedSearchCV for efficiency
        """
        print("Optimizing hyperparameters...")
        
        from sklearn.model_selection import RandomizedSearchCV
        
        # Define parameter grids for each model with reduced search space for efficiency
        param_grids = {
            'Logistic Regression': {
                'C': [0.1, 1, 10],
                'solver': ['liblinear'],
                'penalty': ['l1', 'l2'],
                'max_iter': [1000]
            },
            'Random Forest': {
                'n_estimators': [100, 200],
                'max_depth': [8, 10, 12],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            },
            'Gradient Boosting': {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1],
                'max_depth': [4, 5, 6],
                'subsample': [0.8, 0.9]
            }
        }
        
        # Base models
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42)
        }
        
        best_models = {}
        
        for name, model in models.items():
            print(f"Optimizing {name}...")
            # Use RandomizedSearchCV for faster optimization
            random_search = RandomizedSearchCV(
                model, 
                param_grids[name], 
                n_iter=12,  # Reduced number of iterations for speed
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),  # Reduced CV folds
                scoring='accuracy',
                n_jobs=1,  # Limit parallel jobs to prevent resource contention
                verbose=0,
                random_state=42
            )
            
            random_search.fit(X_train, y_train)
            
            best_models[name] = {
                'model': random_search.best_estimator_,
                'params': random_search.best_params_,
                'score': random_search.best_score_
            }
            
            print(f"  Best params: {random_search.best_params_}")
            print(f"  Best CV score: {random_search.best_score_:.4f}")
        
        return best_models
    
    def train_model(self, match_df):
        """
        Train prediction model with Logistic Regression, Random Forest, and Gradient Boosting
        """
        print("Training model with Logistic Regression, Random Forest, and Gradient Boosting...")
        
        # Define feature columns
        feature_cols = [
            'team1_win_rate', 'team2_win_rate', 'team1_avg_rating', 'team2_avg_rating',
            'team1_avg_acs', 'team2_avg_acs', 'team1_avg_kd', 'team2_avg_kd',
            'team1_avg_adr', 'team2_avg_adr', 'team1_recent_form', 'team2_recent_form',
            'team1_experience', 'team2_experience',
            'win_rate_diff', 'rating_diff', 'acs_diff', 'kd_diff', 'form_diff', 'experience_diff', 
            'h2h_advantage', 'team1_form_consistency', 'team2_form_consistency',
            'team1_performance_score', 'team2_performance_score', 'performance_diff'
        ]
        
        # Prepare data
        X = match_df[feature_cols].fillna(0)
        y = match_df['team1_won']
        
        self.feature_columns = feature_cols
        
        # Feature selection
        X_selected = self.feature_selection(X, y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_selected, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Use RobustScaler for better handling of outliers
        self.scaler = RobustScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Optimize hyperparameters
        best_models = self.optimize_hyperparameters(X_train_scaled, y_train)
        
        # Create ensemble model with Logistic Regression, Random Forest, and Gradient Boosting
        from sklearn.ensemble import VotingClassifier
        ensemble_models = [
            ('lr', best_models['Logistic Regression']['model']),
            ('rf', best_models['Random Forest']['model']),
            ('gb', best_models['Gradient Boosting']['model'])
        ]
        
        # Create voting classifier
        voting_clf = VotingClassifier(
            estimators=ensemble_models,
            voting='soft'
        )
        
        # Train ensemble model
        voting_clf.fit(X_train_scaled, y_train)
        
        # Evaluate ensemble model
        y_pred = voting_clf.predict(X_test_scaled)
        y_pred_proba = voting_clf.predict_proba(X_test_scaled)
        
        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba[:, 1])
        
        print(f"\nEnsemble Model Results:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  AUC: {auc:.4f}")
        
        # Store results
        self.results = best_models
        self.results['Ensemble'] = {
            'model': voting_clf,
            'accuracy': accuracy,
            'auc': auc
        }
        
        # Set the best model
        self.model = voting_clf
        self.best_model_name = "Ensemble"
        
        # Print confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()
        
        return X_test, y_test
    
    def save_model(self, filepath):
        """Save the trained model and related data to disk"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'selected_features': self.selected_features,
            'team_stats': self.team_stats,
            'h2h_matrix': self.h2h_matrix,
            'team_name_mapping': self.team_name_mapping,
            'feature_columns': self.feature_columns,
            'regions': self.regions,
            'results': getattr(self, 'results', None),
            'best_model_name': getattr(self, 'best_model_name', None)
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        """Load a trained model and related data from disk"""
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.selected_features = model_data['selected_features']
            self.team_stats = model_data['team_stats']
            self.h2h_matrix = model_data['h2h_matrix']
            self.team_name_mapping = model_data['team_name_mapping']
            self.feature_columns = model_data['feature_columns']
            self.regions = model_data['regions']
            
            if model_data['results']:
                self.results = model_data['results']
            if model_data['best_model_name']:
                self.best_model_name = model_data['best_model_name']
            
            print(f"Model loaded from {filepath}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

    def predict_match(self, team1, team2):
        """
        Predict match outcome between two teams with enhanced model
        """
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Check cache first
        cache_key = f"{team1}_{team2}"
        if cache_key in self._cache:
            return self._cache[cache_key]
        
        # Normalize team names
        team1_norm = self.normalize_team_name(team1)
        team2_norm = self.normalize_team_name(team2)
        
        if team1_norm not in self.team_stats or team2_norm not in self.team_stats:
            available_teams = list(self.team_stats.keys())[:10]
            print(f"Team not found! Available teams (showing first 10): {available_teams}")
            return None
        
        # Calculate form consistency
        team1_form = self.team_stats[team1_norm]['recent_form']
        team2_form = self.team_stats[team2_norm]['recent_form']
        team1_form_consistency = np.std(team1_form) if len(team1_form) > 1 else 0
        team2_form_consistency = np.std(team2_form) if len(team2_form) > 1 else 0
        
        # Calculate performance score
        team1_perf_score = (
            self.team_stats[team1_norm]['avg_rating'] * 0.3 +
            self.team_stats[team1_norm]['avg_acs'] / 300 * 0.25 +
            self.team_stats[team1_norm]['avg_kd_ratio'] / 3 * 0.25 +
            self.team_stats[team1_norm]['avg_kast'] * 0.2
        )
        team2_perf_score = (
            self.team_stats[team2_norm]['avg_rating'] * 0.3 +
            self.team_stats[team2_norm]['avg_acs'] / 300 * 0.25 +
            self.team_stats[team2_norm]['avg_kd_ratio'] / 3 * 0.25 +
            self.team_stats[team2_norm]['avg_kast'] * 0.2
        )
        
        # Create feature vector
        match_features = {
            'team1_win_rate': self.team_stats[team1_norm]['win_rate'],
            'team2_win_rate': self.team_stats[team2_norm]['win_rate'],
            'team1_avg_rating': self.team_stats[team1_norm]['avg_rating'],
            'team2_avg_rating': self.team_stats[team2_norm]['avg_rating'],
            'team1_avg_acs': self.team_stats[team1_norm]['avg_acs'],
            'team2_avg_acs': self.team_stats[team2_norm]['avg_acs'],
            'team1_avg_kd': self.team_stats[team1_norm]['avg_kd_ratio'],
            'team2_avg_kd': self.team_stats[team2_norm]['avg_kd_ratio'],
            'team1_avg_adr': self.team_stats[team1_norm]['avg_adr'],
            'team2_avg_adr': self.team_stats[team2_norm]['avg_adr'],
            'team1_recent_form': self.team_stats[team1_norm]['recent_form_score'],
            'team2_recent_form': self.team_stats[team2_norm]['recent_form_score'],
            'team1_experience': self.team_stats[team1_norm]['total_matches'],
            'team2_experience': self.team_stats[team2_norm]['total_matches'],
            'win_rate_diff': self.team_stats[team1_norm]['win_rate'] - self.team_stats[team2_norm]['win_rate'],
            'rating_diff': self.team_stats[team1_norm]['avg_rating'] - self.team_stats[team2_norm]['avg_rating'],
            'acs_diff': self.team_stats[team1_norm]['avg_acs'] - self.team_stats[team2_norm]['avg_acs'],
            'kd_diff': self.team_stats[team1_norm]['avg_kd_ratio'] - self.team_stats[team2_norm]['avg_kd_ratio'],
            'form_diff': self.team_stats[team1_norm]['recent_form_score'] - self.team_stats[team2_norm]['recent_form_score'],
            'experience_diff': self.team_stats[team1_norm]['total_matches'] - self.team_stats[team2_norm]['total_matches'],
            'h2h_advantage': 0,
            'team1_form_consistency': team1_form_consistency,
            'team2_form_consistency': team2_form_consistency,
            'team1_performance_score': team1_perf_score,
            'team2_performance_score': team2_perf_score,
            'performance_diff': team1_perf_score - team2_perf_score
        }
        
        # Calculate head-to-head advantage with reduced weight
        if team1_norm in self.h2h_matrix and team2_norm in self.h2h_matrix[team1_norm]:
            h2h_data = self.h2h_matrix[team1_norm][team2_norm]
            total_h2h = h2h_data['wins'] + h2h_data['losses']
            if total_h2h > 0:
                h2h_value = h2h_data['wins'] / total_h2h - 0.5
                # Reduce weight based on number of encounters (max 50% weight)
                weight = min(1.0, total_h2h / 5.0) * 0.5
                match_features['h2h_advantage'] = h2h_value * weight
        
        # Convert to DataFrame and select features
        match_df = pd.DataFrame([match_features])
        
        # Apply feature selection
        if self.selected_features:
            match_df = match_df[self.selected_features]
        
        # Apply scaling
        X = self.scaler.transform(match_df)
        
        # Make prediction
        prediction = self.model.predict(X)[0]
        probabilities = self.model.predict_proba(X)[0]
        
        winner = team1_norm if prediction == 1 else team2_norm
        confidence = max(probabilities)
        
        result = {
            'winner': winner,
            'confidence': confidence,
            'team1_win_prob': probabilities[1],
            'team2_win_prob': probabilities[0],
            'team1': team1_norm,
            'team2': team2_norm,
            'team1_stats': self.team_stats[team1_norm],
            'team2_stats': self.team_stats[team2_norm]
        }
        
        # Cache the result
        self._cache[cache_key] = result
        
        self._display_prediction(result)
        return result
    
    def _display_prediction(self, result):
        """
        Display prediction results nicely formatted
        """
        print(f"\n{'='*60}")
        print(f"MATCH PREDICTION: {result['team1']} vs {result['team2']}")
        print(f"{'='*60}")
        
        print(f"\nPREDICTED WINNER: {result['winner']}")
        print(f"CONFIDENCE: {result['confidence']:.1%}")
        
        print(f"\nWIN PROBABILITIES:")
        print(f"{result['team1']:20s}: {result['team1_win_prob']:.1%}")
        print(f"{result['team2']:20s}: {result['team2_win_prob']:.1%}")
        
        print(f"\nTEAM COMPARISON:")
        print("-" * 50)
        
        stats_to_show = [
            ('Win Rate', 'win_rate', '%'),
            ('Avg Rating', 'avg_rating', ''),
            ('Avg ACS', 'avg_acs', ''),
            ('Avg K/D', 'avg_kd_ratio', ''),
            ('Avg ADR', 'avg_adr', ''),
            ('Recent Form', 'recent_form_score', '%'),
            ('Experience', 'total_matches', ' matches')
        ]
        
        for display_name, stat_key, suffix in stats_to_show:
            team1_val = result['team1_stats'].get(stat_key, 0)
            team2_val = result['team2_stats'].get(stat_key, 0)
            
            if suffix == '%':
                team1_str = f"{team1_val*100:5.1f}%"
                team2_str = f"{team2_val*100:5.1f}%"
            elif suffix == ' matches':
                team1_str = f"{team1_val:5.0f}"
                team2_str = f"{team2_val:5.0f}"
            else:
                team1_str = f"{team1_val:8.2f}"
                team2_str = f"{team2_val:8.2f}"
            
            if team1_val > team2_val:
                arrow = " > "
            elif team1_val < team2_val:
                arrow = " < "
            else:
                arrow = " = "
            
            print(f"{display_name:12s} | {team1_str}{arrow}{team2_str}")
    
    def get_feature_importance(self):
        """
        Display feature importance if available
        """
        if hasattr(self.model, 'feature_importances_'):
            # For ensemble model, get feature importance from Random Forest
            for name, model_info in self.results.items():
                if name == 'Random Forest' and hasattr(model_info['model'], 'feature_importances_'):
                    importance_df = pd.DataFrame({
                        'feature': self.selected_features,
                        'importance': model_info['model'].feature_importances_
                    }).sort_values('importance', ascending=False)
                    
                    self.feature_importance_df = importance_df
                    
                    plt.figure(figsize=(12, 8))
                    sns.barplot(data=importance_df, x='importance', y='feature')
                    plt.title('Feature Importance for VCT Match Prediction (Enhanced ML)')
                    plt.tight_layout()
                    plt.show()
                    
                    return importance_df
            print("Feature importance not available for ensemble model")
            return None
        else:
            print("Model doesn't have feature importance")
            return None
    
    def list_available_teams(self):
        """
        List all available teams organized by region
        """
        print(f"\nAVAILABLE TEAMS ({len(self.team_stats)} total):")
        print("=" * 50)
        
        regions = {}
        for team, stats in self.team_stats.items():
            region = stats['region']
            if region not in regions:
                regions[region] = []
            regions[region].append(team)
        
        for region, teams in regions.items():
            print(f"\n{region} ({len(teams)} teams):")
            for team in sorted(teams):
                win_rate = self.team_stats[team]['win_rate']
                matches = self.team_stats[team]['total_matches']
                print(f"  - {team:20s} ({win_rate:.1%} win rate, {matches} matches)")
    
    def visualize_team_performance(self, team_name=None, region=None):
        """
        Visualize team performance with various charts
        """
        # Close any existing figures to free memory
        plt.close('all')
        
        if team_name:
            team_norm = self.normalize_team_name(team_name)
            if team_norm not in self.team_stats:
                print(f"Team '{team_name}' not found!")
                return
            
            # Single team visualization
            stats = self.team_stats[team_norm]
            
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            fig.suptitle(f"Team Performance: {stats['full_name']}", fontsize=14)
            
            # Win rate pie chart
            wins = stats['wins']
            losses = stats['losses']
            if wins + losses > 0:
                axes[0, 0].pie([wins, losses], labels=['Wins', 'Losses'], autopct='%1.1f%%', startangle=90)
                axes[0, 0].set_title(f"Win Rate: {stats['win_rate']:.1%}")
            
            # Recent form bar chart
            if stats['recent_form']:
                form_labels = [f"Match {i+1}" for i in range(len(stats['recent_form']))]
                form_colors = ['green' if x == 1 else 'red' for x in stats['recent_form']]
                axes[0, 1].bar(form_labels, stats['recent_form'], color=form_colors)
                axes[0, 1].set_title("Recent Form (Last 5 Matches)")
                axes[0, 1].set_ylim(0, 1.1)
                axes[0, 1].set_yticks([0, 1])
                axes[0, 1].set_yticklabels(['Loss', 'Win'])
            
            # Performance metrics radar chart
            metrics = ['Rating', 'ACS', 'K/D', 'ADR', 'KAST']
            values = [
                stats['avg_rating'] / 5,  # Normalize to 0-1
                stats['avg_acs'] / 300,  # Normalize to 0-1
                stats['avg_kd_ratio'] / 3,  # Normalize to 0-1
                stats['avg_adr'] / 200,  # Normalize to 0-1
                stats['avg_kast']  # Already 0-1
            ]
            
            angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
            values += values[:1]  # Complete the loop
            angles += angles[:1]
            
            axes[1, 0].plot(angles, values, 'o-', linewidth=2)
            axes[1, 0].fill(angles, values, alpha=0.25)
            axes[1, 0].set_xticks(angles[:-1])
            axes[1, 0].set_xticklabels(metrics)
            axes[1, 0].set_title("Performance Metrics")
            axes[1, 0].set_ylim(0, 1)
            
            # Experience vs Win Rate scatter plot (for comparison with other teams)
            all_teams = [(t, s['total_matches'], s['win_rate']) for t, s in self.team_stats.items()]
            exp, wr = zip(*[(s[1], s[2]) for s in all_teams])
            
            axes[1, 1].scatter(exp, wr, alpha=0.5, s=30)
            axes[1, 1].scatter(stats['total_matches'], stats['win_rate'], color='red', s=80)
            axes[1, 1].set_title("Experience vs Win Rate")
            axes[1, 1].set_xlabel("Total Matches")
            axes[1, 1].set_ylabel("Win Rate")
            axes[1, 1].annotate(team_norm, 
                               (stats['total_matches'], stats['win_rate']),
                               textcoords="offset points", xytext=(5,5), ha='left', fontsize=8)
            
            plt.tight_layout()
            plt.show()
            
            # Close figure to free memory
            plt.close(fig)
        
        elif region:
            # Regional comparison
            if region not in [r for r in self.regions] + ['International']:
                print(f"Region '{region}' not found!")
                return
            
            region_teams = {t: s for t, s in self.team_stats.items() if s['region'] == region}
            
            if not region_teams:
                print(f"No teams found for region '{region}'")
                return
            
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle(f"Regional Performance: {region}", fontsize=14)
            
            # Team win rates
            teams = list(region_teams.keys())
            win_rates = [region_teams[t]['win_rate'] for t in teams]
            
            axes[0, 0].barh(teams, win_rates)
            axes[0, 0].set_title("Team Win Rates")
            axes[0, 0].set_xlim(0, 1)
            
            # Team experience
            experience = [region_teams[t]['total_matches'] for t in teams]
            axes[0, 1].barh(teams, experience)
            axes[0, 1].set_title("Team Experience (Matches Played)")
            
            # Performance metrics heatmap
            metrics = ['avg_rating', 'avg_acs', 'avg_kd_ratio', 'avg_adr', 'avg_kast']
            metric_data = []
            
            for team in teams:
                team_metrics = [region_teams[team].get(m, 0) for m in metrics]
                metric_data.append(team_metrics)
            
            if metric_data:
                im = axes[1, 0].imshow(metric_data, cmap='viridis')
                axes[1, 0].set_yticks(np.arange(len(teams)))
                axes[1, 0].set_yticklabels(teams, fontsize=8)
                axes[1, 0].set_xticks(np.arange(len(metrics)))
                axes[1, 0].set_xticklabels([m.replace('avg_', '').replace('_', ' ').title() for m in metrics], fontsize=8)
                axes[1, 0].set_title("Performance Metrics Heatmap")
                plt.colorbar(im, ax=axes[1, 0])
            
            # Win Rate vs Rating scatter
            ratings = [region_teams[t]['avg_rating'] for t in teams]
            axes[1, 1].scatter(ratings, win_rates, s=50)
            
            for i, team in enumerate(teams):
                axes[1, 1].annotate(team, (ratings[i], win_rates[i]), 
                                   textcoords="offset points", xytext=(5,5), ha='left', fontsize=7)
            
            axes[1, 1].set_title("Win Rate vs Rating")
            axes[1, 1].set_xlabel("Average Rating")
            axes[1, 1].set_ylabel("Win Rate")
            
            plt.tight_layout()
            plt.show()
            
            # Close figure to free memory
            plt.close(fig)
        
        else:
            print("Please specify either a team name or region for visualization.")
            
    def clear_cache(self):
        """Clear the internal cache to free memory"""
        self._cache.clear()
        print("Cache cleared successfully")
    
    def get_memory_usage(self):
        """Get approximate memory usage of key data structures"""
        import sys
        
        # Calculate memory usage of main data structures
        team_stats_size = sys.getsizeof(self.team_stats)
        for team in self.team_stats.values():
            team_stats_size += sys.getsizeof(team)
            for key, value in team.items():
                team_stats_size += sys.getsizeof(key) + sys.getsizeof(value)
        
        h2h_matrix_size = sys.getsizeof(self.h2h_matrix)
        for team1 in self.h2h_matrix.values():
            h2h_matrix_size += sys.getsizeof(team1)
            for team2 in team1.values():
                h2h_matrix_size += sys.getsizeof(team2)
                for key, value in team2.items():
                    h2h_matrix_size += sys.getsizeof(key) + sys.getsizeof(value)
        
        all_data_size = sys.getsizeof(self.all_data)
        for source in self.all_data.values():
            all_data_size += sys.getsizeof(source)
            for key, df in source.items():
                all_data_size += sys.getsizeof(key)
                if hasattr(df, 'memory_usage'):
                    all_data_size += df.memory_usage(deep=True).sum()
        
        cache_size = sys.getsizeof(self._cache)
        for key, value in self._cache.items():
            cache_size += sys.getsizeof(key) + sys.getsizeof(value)
        
        total_size = team_stats_size + h2h_matrix_size + all_data_size + cache_size
        
        # Convert to MB for readability
        team_stats_mb = team_stats_size / (1024 * 1024)
        h2h_matrix_mb = h2h_matrix_size / (1024 * 1024)
        all_data_mb = all_data_size / (1024 * 1024)
        cache_mb = cache_size / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        
        print(f"Memory Usage Summary:")
        print(f"  Team Statistics: {team_stats_mb:.2f} MB")
        print(f"  Head-to-Head Matrix: {h2h_matrix_mb:.2f} MB")
        print(f"  All Data: {all_data_mb:.2f} MB")
        print(f"  Cache: {cache_mb:.2f} MB")
        print(f"  Total: {total_mb:.2f} MB")
        
        return {
            'team_stats': team_stats_mb,
            'h2h_matrix': h2h_matrix_mb,
            'all_data': all_data_mb,
            'cache': cache_mb,
            'total': total_mb
        }


def main(data_path):
    """
    Main function to run VCT Champions 2025 prediction
    """
    print("=== VCT CHAMPIONS 2025 PREDICTION MODEL - OPTIMIZED ML PERFORMANCE ===")
    
    # Initialize predictor
    predictor = VCTMultiRegionPredictor(data_path)
    
    # Create team name mappings
    predictor.create_team_name_mapping()
    
    # Load all data
    all_data = predictor.load_all_regional_data()
    
    if not all_data:
        print("No data loaded. Please check your data path.")
        return None
    
    # Create team statistics
    team_stats = predictor.create_team_statistics()
    if not team_stats:
        print("No team statistics created.")
        return None
    
    # Create head-to-head matrix
    h2h_matrix = predictor.create_head_to_head_matrix()
    
    # Prepare training data
    match_df = predictor.prepare_match_features()
    
    if len(match_df) == 0:
        print("No match data available for training.")
        return None
    
    print(f"Training data prepared: {len(match_df)} matches")
    
    # Show memory usage
    print("\n=== MEMORY USAGE ===")
    predictor.get_memory_usage()
    
    # Train model
    X_test, y_test = predictor.train_model(match_df)
    
    # Show feature importance
    print("\n=== FEATURE IMPORTANCE ===")
    importance = predictor.get_feature_importance()
    if importance is not None:
        for i, row in importance.head().iterrows():
            print(f"{i+1}. {row['feature']}: {row['importance']:.4f}")
    
    # Show top teams by region
    print("\n=== TOP TEAMS BY REGION ===")
    regions = {}
    for team, stats in team_stats.items():
        region = stats['region']
        if region not in regions:
            regions[region] = []
        
        # Calculate composite score
        score = (stats['win_rate'] * 0.4 + 
                stats['avg_rating']/5 * 0.4 + 
                stats['recent_form_score'] * 0.2)
        regions[region].append((team, score, stats))
    
    for region, teams in regions.items():
        print(f"\n{region}:")
        sorted_teams = sorted(teams, key=lambda x: x[1], reverse=True)[:5]
        for i, (team, score, stats) in enumerate(sorted_teams, 1):
            print(f"  {i}. {team}: {stats['win_rate']:.1%} win rate, {stats['avg_rating']:.2f} rating")
    
    return predictor


def interactive_menu(predictor):
    """
    Interactive menu for making predictions and exploring data
    """
    while True:
        print(f"\n{'='*50}")
        print("VCT CHAMPIONS 2025 PREDICTION MENU")
        print(f"{'='*50}")
        print("1. Predict Single Match")
        print("2. Show Top Teams by Region") 
        print("3. List All Available Teams")
        print("4. Show Team Statistics")
        print("5. Visualize Team Performance")
        print("6. Visualize Regional Performance")
        print("7. Exit")
        
        choice = input("\nChoose option (1-7): ").strip()
        
        if choice == '1':
            predict_single_match(predictor)
        elif choice == '2':
            show_top_teams_detailed(predictor)
        elif choice == '3':
            predictor.list_available_teams()
        elif choice == '4':
            show_team_details(predictor)
        elif choice == '5':
            team_name = input("Enter team name: ").strip()
            predictor.visualize_team_performance(team_name=team_name)
        elif choice == '6':
            region = input("Enter region (Americas, China, EMEA, Pacific, International): ").strip()
            predictor.visualize_team_performance(region=region)
        elif choice == '7':
            print("Thank you for using VCT Predictor!")
            break
        else:
            print("Invalid choice. Please try again.")


def predict_single_match(predictor):
    """
    Interface for single match prediction
    """
    print(f"\nSINGLE MATCH PREDICTION")
    print("-" * 30)
    
    available_teams = list(predictor.team_stats.keys())
    
    print("Enter team names (or type 'list' to see all teams):")
    team1 = input("Team 1: ").strip()
    
    if team1.lower() == 'list':
        predictor.list_available_teams()
        return
    
    team2 = input("Team 2: ").strip()
    
    # Find best matches for team names
    team1_match = find_best_team_match(team1, available_teams, predictor)
    team2_match = find_best_team_match(team2, available_teams, predictor)
    
    if not team1_match:
        print(f"Team '{team1}' not found!")
        suggest_similar_teams(team1, available_teams, predictor)
        return
    
    if not team2_match:
        print(f"Team '{team2}' not found!")
        suggest_similar_teams(team2, available_teams, predictor)
        return
    
    if team1_match != team1 or team2_match != team2:
        print(f"Using closest matches: {team1_match} vs {team2_match}")
    
    predictor.predict_match(team1_match, team2_match)


def find_best_team_match(query, available_teams, predictor):
    """
    Find best matching team name using string similarity
    """
    query_lower = query.lower()
    
    # Exact match first
    for team in available_teams:
        if team.lower() == query_lower:
            return team
    
    # Use string similarity matching
    best_match = predictor.find_best_match(query, available_teams, threshold=70)
    
    if best_match:
        return best_match
    
    # Partial match as fallback
    matches = []
    for team in available_teams:
        if query_lower in team.lower() or team.lower() in query_lower:
            matches.append(team)
    
    if matches:
        # Return the shortest match (most likely to be correct)
        return min(matches, key=len)
    
    return None


def suggest_similar_teams(query, available_teams, predictor):
    """
    Suggest similar team names when no match found
    """
    query_lower = query.lower()
    suggestions = []
    
    # Find teams with high similarity scores
    for team in available_teams:
        score = predictor.string_similarity(query, team)
        if score >= 60:  # 60% similarity threshold
            suggestions.append((team, score))
    
    # Sort by score (highest first)
    suggestions.sort(key=lambda x: x[1], reverse=True)
    
    if suggestions:
        print(f"Did you mean one of these teams?")
        for i, (team, score) in enumerate(suggestions[:5], 1):
            print(f"  {i}. {team} (similarity: {score:.0f}%)")
    else:
        # Fallback to partial matches
        for team in available_teams:
            if any(word in team.lower() for word in query_lower.split()) or \
                team.lower().startswith(query_lower[:3]) if len(query_lower) >= 3 else False:
                suggestions.append(team)
        
        if suggestions:
            print(f"Did you mean one of these teams?")
            for i, team in enumerate(suggestions[:5], 1):
                print(f"  {i}. {team}")
        else:
            print("Type 'list' to see all available teams.")


def show_top_teams_detailed(predictor):
    """
    Show detailed top teams analysis by region
    """
    print(f"\nTOP TEAMS ANALYSIS BY REGION")
    print("-" * 50)
    
    regions = {}
    for team, stats in predictor.team_stats.items():
        region = stats['region']
        if region not in regions:
            regions[region] = []
        
        # Calculate composite score
        score = (stats['win_rate'] * 0.4 + 
                stats['avg_rating']/5 * 0.4 + 
                stats['recent_form_score'] * 0.2)
        regions[region].append((team, score, stats))
    
    for region, teams in regions.items():
        print(f"\n{region} REGION:")
        print("-" * 20)
        sorted_teams = sorted(teams, key=lambda x: x[1], reverse=True)[:8]
        
        for i, (team, score, stats) in enumerate(sorted_teams, 1):
            print(f"{i:2d}. {team:20s}")
            print(f"    Win Rate: {stats['win_rate']:.1%} | Rating: {stats['avg_rating']:.2f}")
            print(f"    Matches: {stats['total_matches']:2d} | Recent Form: {stats['recent_form_score']:.1%}")
            print(f"    K/D: {stats['avg_kd_ratio']:.2f} | ACS: {stats['avg_acs']:.1f}")
            print()


def show_team_details(predictor):
    """
    Show detailed statistics for a specific team
    """
    print(f"\nTEAM DETAILED STATISTICS")
    print("-" * 30)
    
    team_name = input("Enter team name: ").strip()
    team_match = find_best_team_match(team_name, list(predictor.team_stats.keys()), predictor)
    
    if not team_match:
        print(f"Team '{team_name}' not found!")
        suggest_similar_teams(team_name, list(predictor.team_stats.keys()), predictor)
        return
    
    stats = predictor.team_stats[team_match]
    
    print(f"\n{'='*50}")
    print(f"TEAM PROFILE: {stats['full_name']}")
    print(f"{'='*50}")
    
    print(f"Region: {stats['region']}")
    print(f"Full Name: {stats['full_name']}")
    print(f"Short Name: {stats['short_name']}")
    print()
    
    print(f"MATCH RECORD:")
    print(f"  Total Matches: {stats['total_matches']}")
    print(f"  Wins: {stats['wins']}")
    print(f"  Losses: {stats['losses']}")
    print(f"  Win Rate: {stats['win_rate']:.1%}")
    print()
    
    print(f"PLAYER STATISTICS (Averages):")
    print(f"  Rating: {stats['avg_rating']:.3f}")
    print(f"  ACS: {stats['avg_acs']:.1f}")
    print(f"  K/D Ratio: {stats['avg_kd_ratio']:.3f}")
    print(f"  ADR: {stats['avg_adr']:.1f}")
    print(f"  KAST: {stats['avg_kast']:.1%}")
    print()
    
    print(f"RECENT PERFORMANCE:")
    print(f"  Recent Form Score: {stats['recent_form_score']:.1%}")
    if stats['recent_form']:
        form_display = ['W' if x == 1 else 'L' for x in stats['recent_form']]
        print(f"  Last {len(form_display)} matches: {' '.join(form_display)}")


def optimize_memory_usage(predictor):
    """
    Optimize memory usage by clearing unnecessary data
    """
    print("Optimizing memory usage...")
    
    # Show memory usage before optimization
    print("\nBefore optimization:")
    mem_before = predictor.get_memory_usage()
    
    # Clear cache
    predictor.clear_cache()
    
    # Optionally clear raw data if not needed for further analysis
    # Uncomment the following lines if you want to clear raw data
    # print("Clearing raw data to free memory...")
    # predictor.all_data.clear()
    
    # Show memory usage after optimization
    print("\nAfter optimization:")
    mem_after = predictor.get_memory_usage()
    
    reduction = mem_before['total'] - mem_after['total']
    reduction_pct = (reduction / mem_before['total']) * 100 if mem_before['total'] > 0 else 0
    
    print(f"\nMemory reduction: {reduction:.2f} MB ({reduction_pct:.1f}%)")


if __name__ == "__main__":
    # Set your data path here - use raw string or forward slashes
    DATA_PATH = r"C:\Users\Ubaidil\Downloads\FadhlanCode\ChampsParis"
    # Alternative with forward slashes:
    # DATA_PATH = "C:/Users/Ubaidil/Downloads/FadhlanCode/ChampsParis"
    
    print("Initializing VCT Champions 2025 Prediction Model...")
    print("Loading and processing data...")
    
    predictor = main(DATA_PATH)
    
    if predictor:
        print(f"\n=== MODEL SUMMARY ===")
        print(f"Best Model: {predictor.best_model_name}")
        print(f"Total Teams: {len(predictor.team_stats)}")
        print(f"Regions Analyzed: {len(predictor.regions)}")
        
        # Show memory optimization option
        print(f"\n=== MEMORY OPTIMIZATION ===")
        choice = input("Would you like to optimize memory usage? (y/n): ").strip().lower()
        if choice == 'y':
            optimize_memory_usage(predictor)
        
        # Start interactive menu
        interactive_menu(predictor)