import sklearn
import pandas as pd
import kmapper as km
from pathlib import Path
import matplotlib.pyplot as plt

data_path = Path("../Data/csvData/Penn_2024_Gen_Data.csv")  # update path if needed

# Load without headers
df = pd.read_csv(data_path, header=None, delimiter=",", dtype=str)

print("Preview (no headers):")
print(df.head())

# Select column indices based on your understanding of the data layout.
# Adjust as needed — here's an educated guess:
numeric_col_indices = [
    0, #Election Year                           4            Numeric
    1, #Election Type(G=General)                1            Character
    2, #County Code * 2            Numeric
    3, #Precinct Code                            7            Numeric
    4, #Candidate Office Rank                    2            Numeric
    5, #Candidate District                        3            Numeric
    6, #Candidate Party Rank                    2            Numeric
    7, #Candidate Ballot Position                2            Numeric
    8, #Candidate Office Code * 3            Character
    9, #Candidate Party Code * 3            Character
    10, #Candidate Number                        7            Numeric
    11, #Candidate Last Name                        50            Character
    12, #Candidate First Name                    50            Character
    13, #Candidate Middle Name                    50            Character
    14, #Candidate Suffix                        10            Character
    15, #Vote Total                                7            Numeric
    16, #Yes Vote Total                            7            Numeric
    17, #No Vote Total                            7            Numeric
    18, #U.S.Congressional District                2            Numeric
    19, #State Senatorial District                2            Numeric
    20, #State House District                    3            Numeric
    21, #Municipality Type Code * 1            Numeric
    22, #Municipality Name                        23            Character
    23, #Municipality Breakdown Code 1            1            Character
    24, #Municipality Breakdown Name 1            21            Character
    25, #Municipality Breakdown Code 2            1            Character
    26, #Municipality Breakdown Name 2            21            Character
    27, #Bi - County Code **             2            Numeric
    28, #MCD Code                                3            Numeric
    29, #FIPS Code                                3            Numeric
    30, #VTD code                                4            Numeric
    31, #BallotQuestion                            500            Character
    32, #RecordType                                15            Character
    33, #Previous Precinct Code                    7            Numeric
    34, #Previous U.S.Congressional District    2            Numeric
    35, #Previous State Senatorial District        2            Numeric
    36, #Previous State House District            3            Numeric
]

# Convert to numeric and drop rows with invalid/missing values
df[numeric_col_indices] = df[numeric_col_indices].apply(pd.to_numeric, errors="coerce")
df_clean = df.dropna(subset=numeric_col_indices)

# Convert to NumPy array
data = df_clean[numeric_col_indices].to_numpy()

# Run KeplerMapper
mapper = km.KeplerMapper(verbose=1)

lens = mapper.fit_transform(data, projection="l2norm")

graph = mapper.map(
    lens,
    data,
    clusterer=sklearn.cluster.DBSCAN(eps=10, min_samples=5),
    cover=km.Cover(n_cubes=15, perc_overlap=0.2),
)

# Output
output_path = Path("output")
output_path.mkdir(exist_ok=True)

mapper.visualize(graph, path_html=str(output_path / "election_mapper.html"), custom_tooltips=None)
km.draw_matplotlib(graph)
plt.show()