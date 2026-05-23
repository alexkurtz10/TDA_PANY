import gudhi
import persim
import numpy as np
import networkx as nx
from functools import partial
import matplotlib.pyplot as plt
from persim import plot_diagrams
from gerrychain.proposals import recom
from gerrychain import (Partition, Graph, MarkovChain, updaters, constraints, accept, Election)

# Note: in our shapefile, a field is constructed as follows: STR##S##, with the first three letters being the party,
# the next two being the year of the election, the following being a G for general election or E for enrollment, and
# finally a two-letter code for the specific election at: https://latfor.state.ny.us/data/2020vote/2020vote_doc.pdf
# Here, 1 is the presidential, 3 the US senate, 6 the US congress, 28 the state senate and 30 the state assembly.

# Also, one voting district, encompassing Liberty and Ellis islands, has been pre-removed from the shapefile because it
# neighbors no other district,complicating our math. Conveniently, it contains no voters.

graph = Graph.from_file("./Data/NY/NY.shp")

# A list of elections we can choose to track
elections = [   # New York State Senate in 2016, 2018, and 2020
    Election("NYS16", {"Democratic": "DEM16G28", "Republican": "REP16G28"}),
    Election("NYS18", {"Democratic": "DEM18G28", "Republican": "REP18G28"}),
    Election("NYS20", {"Democratic": "DEM20G28", "Republican": "REP20G28"}),
    # New York State Assembly in 2016, 2018, and 2020
    Election("NYA16", {"Democratic": "DEM16G30", "Republican": "REP16G30"}),
    Election("NYA18", {"Democratic": "DEM18G30", "Republican": "REP18G30"}),
    Election("NYA20", {"Democratic": "DEM20G30", "Republican": "REP20G30"}),
    # US Congress in 2016, 2018, and 2020
    Election("CON16", {"Democratic": "DEM16G6", "Republican": "REP16G6"}),
    Election("CON18", {"Democratic": "DEM18G6", "Republican": "REP18G6"}),
    Election("CON20", {"Democratic": "DEM20G6", "Republican": "REP20G6"}),
    # US Senate in 2016 and 2020
    Election("SEN16", {"Democratic": "DEM16G3", "Republican": "REP16G3"}),
    Election("SEN18", {"Democratic": "DEM18G3", "Republican": "REP18G3"}),
    # US President in 2016 and 2020
    Election("PRES16", {"Democratic": "DEM16G1", "Republican": "REP16G1"}),
    Election("PRES20", {"Democratic": "DEM20G1", "Republican": "REP20G1"})
]

# Population updater, for computing how close to equality the district
# populations are. "TOT20G6" is the total number of registered voters for the 2020
# congressional elections, but this may need be updated depending on what election
# you are looking at. Sorry.
my_updaters = {"population": updaters.Tally("TOT20G6", alias="population")}

# Election updaters, for computing election results using the vote totals
# from our shapefile.
election_updaters = {election.name: election for election in elections}
my_updaters.update(election_updaters)

initial_partition = Partition(graph, assignment="CON24_DIST", updaters=my_updaters)

ideal_population = sum(initial_partition["population"].values()) / len(initial_partition)

proposal = partial(recom, pop_col="TOT20G6", pop_target=ideal_population, epsilon=0.5, node_repeats=1)

compactness_bound = constraints.UpperBound(
  lambda p: len(p["cut_edges"]),
  2*len(initial_partition["cut_edges"])
)

pop_constraint = constraints.within_percent_of_ideal_population(initial_partition, .4)

chain = MarkovChain(proposal=proposal, constraints=[pop_constraint, compactness_bound], accept=accept.always_accept,
    initial_state=initial_partition, total_steps=100)     # total steps here is the length of chain

plots16 = []             # our eventual list of persistent homology graphs for PRES16, to be combined
plots20 = []

for i in range(10):      # the range here is the number of markov chains we want to compute
    for partition in chain.with_progress_bar():
        last_partition = partition      # we just want to record the last partition the chain produces
    from collections import defaultdict

    # Initializing some dicts to turn our graph of precincts into a graph of districts
    rep_votes_by_district16 = defaultdict(int)
    dem_votes_by_district16 = defaultdict(int)
    rep_votes_by_district20 = defaultdict(int)
    dem_votes_by_district20 = defaultdict(int)

    assignment = last_partition.assignment
    district_graph = nx.Graph()

    for precinct in last_partition.graph:       # recording republican, democrat vote totals per district
        district = last_partition.assignment[precinct]
        rep_votes16 = last_partition.graph.nodes[precinct].get("REP16G1", 0)
        dem_votes16 = last_partition.graph.nodes[precinct].get("DEM16G1", 0)
        rep_votes20 = last_partition.graph.nodes[precinct].get("REP20G6", 0)
        dem_votes20 = last_partition.graph.nodes[precinct].get("DEM20G6", 0)

        rep_votes_by_district16[district] += rep_votes16
        dem_votes_by_district16[district] += dem_votes16
        rep_votes_by_district20[district] += rep_votes20
        dem_votes_by_district20[district] += dem_votes20

    for u, v in last_partition.graph.edges():   # creating a graph of districts instead of precincts
        district_u = assignment[u]
        district_v = assignment[v]
        # Add edge only if the two precincts are in different districts
        if district_u != district_v:
            district_graph.add_edge(district_u, district_v)

    crit_values16=[]
    crit_values20=[]
    for district in district_graph.nodes:   # calculating the share of ppl who voted rep or dem that voted rep
        district_graph.nodes[district]["rep_share16"] = rep_votes_by_district16[district] / (
                    rep_votes_by_district16[district] + dem_votes_by_district16[district])
        district_graph.nodes[district]["rep_share20"] = rep_votes_by_district20[district] / (
                    rep_votes_by_district20[district] + dem_votes_by_district20[district])
        crit_values16.append(district_graph.nodes[district]["rep_share16"])
        crit_values20.append(district_graph.nodes[district]["rep_share20"])
    crit_values16 = sorted(crit_values16)   # creating a list of all rep vote shares, so we know what the values that
                                            # homology changes at are
    crit_values20 = sorted(crit_values20)

    st = gudhi.SimplexTree()            # initiating a gudhi simplex tree. this lets us track persistent homology of a
                                        # filtered simplicial complex, in this case a filtered graph

    sorted_nodes = sorted(district_graph.nodes(data=True), key=lambda x: x[1]['rep_share16'])

    added_nodes = set()
    for threshold in sorted(crit_values16):   # creating a set of subgraphs in the filtered graph, and making the filtered
        for node, data in sorted_nodes:     # simplicial complex to be analyzed
            if data['rep_share16'] <= threshold and node not in added_nodes:
                added_nodes.add(node)
                st.insert([int(node)], filtration=threshold)
        for u, v in district_graph.edges:
            if u in added_nodes and v in added_nodes:
                st.insert([int(u), int(v)], filtration=threshold)
    plots16.append(st)

    st = gudhi.SimplexTree()  # initiating a gudhi simplex tree. this lets us track persistent homology of a
    # filtered simplicial complex, in this case a filtered graph

    sorted_nodes = sorted(district_graph.nodes(data=True), key=lambda x: x[1]['rep_share20'])

    added_nodes = set()
    for threshold in sorted(crit_values20):  # creating a set of subgraphs in the filtered graph, and making the filtered
        for node, data in sorted_nodes:  # simplicial complex to be analyzed
            if data['rep_share20'] <= threshold and node not in added_nodes:
                added_nodes.add(node)
                st.insert([int(node)], filtration=threshold)
        for u, v in district_graph.edges:
            if u in added_nodes and v in added_nodes:
                st.insert([int(u), int(v)], filtration=threshold)
    plots20.append(st)

persistence_combined16 = []
persistence_combined20 = []

# This section just converts our plots to matrices
for st in plots16:  # Compute persistence pairs
    diag = st.persistence()
    h0 = []
    for dim, pair in diag:
        if dim == 0:
            birth, death = pair
            if death == float('inf'):
                death = 1   # all components that persist to 1=100%, persist infinitely, so replace infinity with 1
            h0.append([birth, death])

    h0_array = np.array(h0, dtype=np.float32)
    if h0_array.size > 0:
        persistence_combined16.append(h0_array)
for st in plots20:  # Compute persistence pairs
    diag = st.persistence()
    h0 = []
    for dim, pair in diag:
        if dim == 0:
            birth, death = pair
            if death == float('inf'):
                death = 1   # all components that persist to 1=100%, persist infinitely, so replace infinity with 1
            h0.append([birth, death])

    h0_array = np.array(h0, dtype=np.float32)
    if h0_array.size > 0:
        persistence_combined20.append(h0_array)

def compute_bijection(Di, Dj):
    """
    Use persim.wasserstein to compute the optimal bijection (matching=True).
    Returns indices for Di and Dj that correspond to the optimal matching.
    """
    distance, matching = persim.wasserstein(Di, Dj, matching=True)
    row_ind = [m[0] for m in matching if m[0] is not None and m[1] is not None]
    col_ind = [m[1] for m in matching if m[0] is not None and m[1] is not None]
    return np.array(row_ind), np.array(col_ind)
def compute_frechet_mean(diagrams, max_iter=100):
    current_mean = diagrams[0]
    for iteration in range(max_iter):
        updated_mean = []
        for i in range(len(current_mean)):
            matched_points = []
            for D in diagrams:
                distance, matching = persim.wasserstein(current_mean, D, matching=True)
                for m in matching:
                    if m[0] == i:
                        if m[1] is not None:
                            try:
                                matched_points.append(np.array(D[m[1]]))
                            except IndexError:
                                continue
                        else:   # Project unmatched points to diagonal
                            b, d = current_mean[m[0]]
                            matched_points.append(np.array([min(b, d), min(b, d)]))
            if matched_points:
                updated_mean.append(np.mean(matched_points, axis=0))
            else:
                updated_mean.append(current_mean[i])  # fallback if no matches

        updated_mean = np.array(updated_mean)
        current_mean = updated_mean
    return current_mean

result_mean16 = compute_frechet_mean(persistence_combined16)
result_mean20 = compute_frechet_mean(persistence_combined20)

"""
This section is to be commented or uncommented at will (at least until I make some functions to pretty this up. It
graphs various important datasets.
"""

# Run this if you want to plot just the overlapping persistance diagrams for PRES16 on every chain
# for st in plots16:    # making the final graph
#     h0 = [(birth, death) for dim, (birth, death) in st.persistence(min_persistence=0) if dim == 0]
#     persistence_combined16.append(np.array(h0, dtype=np.float32))
# plot_diagrams(persistence_combined16, legend=False, show=True)

# Run this if you want to print the Frechet mean of just PRES16
# plot_diagrams([result_mean16], labels=["Frechet Mean for CON16"], show=True)

# Run this if you want to print the Frechet means of PRES16 and PRES12
# plot_diagrams([result_mean16, result_mean20], labels=["Frechet Mean for CON16", "Frechet Mean for CON20"], show=True)

# Run this to print the matching of the Frechet means of PRES16 and PRES12
result_matching = persim.wasserstein(result_mean16, result_mean20, matching=True)[1]
matching_graph = persim.wasserstein_matching(result_mean16, result_mean20, matching=result_matching ,labels=
    ["Frechet Mean for CON16", "Frechet Mean for CON20"])
plt.show()
