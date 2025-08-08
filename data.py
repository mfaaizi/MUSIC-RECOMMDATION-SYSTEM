import pandas as pd

# Define the required columns
columns = [
    'genre_ids', 'artist_name', 'composer', 'lyricist',
    'language', 'city', 'bd', 'gender', 'registered_via',
    'membership_days', 'song_length_minutes', 'registration_year',
    'msno', 'source_system_tab', 'source_screen_name', 'source_type', 'song_id'
]

# Create dummy data
data = [
    ['465', 'Artist A', 'Composer A', 'Lyricist A', 1, 3, 25, 'male', 9, 600, 2015,
     'msno_001', 'discover', 'Discover Feature', 'local-library', 'song_001'],
    ['958', 'Artist B', 'Composer B', 'Lyricist B', 10, 5, 22, 'female', 7, 245, 2014,
     'msno_002', 'my library', 'My library', 'radio', 'song_002'],
]

# Convert to DataFrame
df = pd.DataFrame(data, columns=columns)

# Save to CSV
df.to_csv("test.csv", index=False)

print("✅ test.csv created with correct structure and dummy data.")
