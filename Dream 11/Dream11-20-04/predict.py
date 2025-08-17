import pandas as pd
import joblib

from create_features import create_features  # make sure this file exists


model_bat = joblib.load('model_batsman.pkl')
model_bowl = joblib.load('model_bowler.pkl')

with open('features_batsman.txt') as f:
    features_bat = f.read().splitlines()

with open('features_bowler.txt') as f:
    features_bowl = f.read().splitlines()

input_df = pd.read_csv('SquadPlayerNames_IndianT20League - Match_1.csv', delimiter=';') 



def map_player_ids(players_df, people_df):
    players_df['normalized_name'] = players_df['Player Name'].str.lower().str.strip()
    people_df['normalized_name'] = people_df['unique_name'].str.lower().str.strip()

    merged_df = players_df.merge(
        people_df[['identifier', 'normalized_name']],
        on='normalized_name',
        how='left'
    )

    merged_df.rename(columns={'identifier': 'player_id'}, inplace=True)

    merged_df.drop(columns=['normalized_name'], inplace=True)

    return merged_df

people_df = pd.read_csv('people_naman.csv', delimiter=';')

input_df = map_player_ids(input_df, people_df)

print(input_df)



batsmen_df, bowlers_df  = create_features()
# # Select relevant features

# X_bat = batsmen_df[features_bat]
# X_bowl = bowlers_df[features_bowl]

# # Predict
# batsmen_df['predicted_score'] = model_bat.predict(X_bat)
# bowlers_df['predicted_score'] = model_bowl.predict(X_bowl)

# # Combine and sort
# final_output = pd.concat([batsmen_df, bowlers_df]).sort_values(by='predicted_score', ascending=False)

# # Save or print
# print(final_output[['player_name', 'role', 'predicted_score']])
# # final_output.to_csv('predictions_output.csv', index=False)


batsman_ids = set(batsmen_df['player_id'])
bowler_ids = set(bowlers_df['player_id'])

def determine_role(player_id):
    is_batsman = player_id in batsman_ids
    is_bowler = player_id in bowler_ids

    if is_batsman and is_bowler:
        return 'ALL'
    elif is_batsman:
        return 'BAT'
    elif is_bowler:
        return 'BOWL'
    else:
        return 'Unknown'

input_df['Role'] = input_df['player_id'].apply(determine_role)

print(input_df[['Player Name', 'player_id', 'Role']])

batsman_player_ids = input_df[input_df['Role'].isin(['BAT', 'ALL'])]['player_id']
bowler_player_ids = input_df[input_df['Role'].isin(['BOWL', 'ALL'])]['player_id']

X_bat = batsmen_df.loc[batsmen_df['player_id'].isin(batsman_player_ids), features_bat]
X_bowl = bowlers_df.loc[bowlers_df['player_id'].isin(bowler_player_ids), features_bowl]


# Impute NaN values with 0 before prediction
X_bat = X_bat.fillna(0)
X_bowl = X_bowl.fillna(0)


print("Shape of X_bat:", X_bat.shape)
print("Shape of X_bowl:", X_bowl.shape)

print("\nX_bat head:")
print(X_bat.head())
print("\nX_bowl head:")
print(X_bowl.head())

if not X_bat.empty:
    bat_player_ids_in_X = batsmen_df.loc[X_bat.index, 'player_id']
    bat_predictions = model_bat.predict(X_bat)
    bat_pred_df = pd.DataFrame({'player_id': bat_player_ids_in_X, 'predicted_bat_score': bat_predictions})
else:
    bat_pred_df = pd.DataFrame(columns=['player_id', 'predicted_bat_score']) 

if not X_bowl.empty:
    bowl_player_ids_in_X = bowlers_df.loc[X_bowl.index, 'player_id']
    bowl_predictions = model_bowl.predict(X_bowl)
    bowl_pred_df = pd.DataFrame({'player_id': bowl_player_ids_in_X, 'predicted_bowl_score': bowl_predictions})
else:
    bowl_pred_df = pd.DataFrame(columns=['player_id', 'predicted_bowl_score']) 

output_df = input_df.copy()
output_df = output_df.merge(bat_pred_df, on='player_id', how='left')
output_df = output_df.merge(bowl_pred_df, on='player_id', how='left')

def calculate_final_score(row):
    role = row['Role']
    bat_score = row['predicted_bat_score']
    bowl_score = row['predicted_bowl_score']

    if role == 'BAT':
        return bat_score if pd.notna(bat_score) else 0
    elif role == 'BOWL':
        return bowl_score if pd.notna(bowl_score) else 0
    elif role == 'ALL':
        score = (bat_score if pd.notna(bat_score) else 0) + \
                (bowl_score if pd.notna(bowl_score) else 0)
        return score
    else: 
        return 0 

output_df['predicted_score'] = output_df.apply(calculate_final_score, axis=1)

final_output = output_df.sort_values(by='predicted_score', ascending=False)

print(final_output[['Player Name', 'Team', 'Role', 'player_id', 'predicted_bat_score', 'predicted_bowl_score', 'predicted_score']])