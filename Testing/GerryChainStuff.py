from gerrychain import Graph, Partition
from gerrychain.updaters import Tally, cut_edges
import geopandas as gpd

# turning our shapefile into a GeoDataFrame
data_path = "../Data/PA/PA.shp"
data = gpd.read_file(data_path)

# turning our GeoDataFrame into a graph in GerryChain
graph = Graph.from_file(data_path)

# creating an initial partition of voting precincts into congressional districts
# initial_partition = Partition(
#     graph,
#     assignment="REMEDIAL",    # tracking districts drawn up in 2018 (not current ones)
#     updaters={
#         "population": Tally("TOTPOP", alias="population"),
#         "cut_edges": cut_edges,
#     }
# )

# listing out the population of each voting district
# for district, pop in initial_partition["population"].items():
#     print(f"District {district}: {pop}")


from gerrychain import MarkovChain
from gerrychain.constraints import single_flip_contiguous
from gerrychain.proposals import propose_random_flip
from gerrychain.accept import always_accept

# # setting up a Markov chain based on our initial partition, not running it yet
# chain = MarkovChain(
#     proposal=propose_random_flip,
#     constraints=[single_flip_contiguous],
#     accept=always_accept,                   # implement Metropolis here
#     initial_state=initial_partition,
#     total_steps=1000
# )

# printing the population of district 1 at each step in the chain
# i = 1
# for partition in chain:
#     print(f"Step {i} population for district 1: {partition['population']['01']}")
#     i += 1

from gerrychain import Election

# setting up the election updater, by naming it PRES16 and telling GerryChain where to find Rep and Dem vote counts
election = Election("PRES16", {"Dem": "T16PRESD", "Rep": "T16PRESR"})

# creating an initial partition for a Markov chain that will track the PRES16 election
initial_partition_2 = Partition(
    graph,
    assignment="REMEDIAL",   # we'll track the districts from 2018 (even though this is data from 2016)
    updaters={
        "population": Tally("TOTPOP", alias="population"),
        "cut_edges": cut_edges,
        "PRES16": election
    }
)

from gerrychain.constraints import contiguous

from gerrychain.constraints import contiguous

# setting up our chain to track PRES16
chain_2 = MarkovChain(
    proposal=propose_random_flip,
    constraints=[contiguous],
    accept=always_accept,
    initial_state=initial_partition_2,
    total_steps=1000
)

# listing our the Dem vote shares for PRES16 across the congressional districts of Pennsylvania (from 2018)
# for (i, partition) in enumerate(chain_2):
#     print(f"Step {i} Democratic vote share for district 1: "
#           f"{partition['PRES16'].percents('Dem')[1]:0.4f}")

import pandas

# making a list of democrat voting percents at every point in the chain
d_percents = []
for partition in chain_2:
    # We use the sorted function here to ensure that the data is in the same order
    # as the districts assignments
    d_percents.append(sorted(partition["PRES16"].percents("Dem")))

# converting this data into a dataframe
data = pandas.DataFrame(d_percents)

import matplotlib.pyplot as plt

# plotting the dang ol data
ax = data.boxplot(positions=range(len(data.columns)))
plt.plot(data.iloc[0], "ro")

# showing us the dang ol graph of the data
plt.show()
