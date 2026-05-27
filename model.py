import networkx as nx
import numpy as np
from mesa import Model
from mesa.space import NetworkGrid
from mesa.datacollection import DataCollector
from agents import MisinformationAgent


# Helper function to compute the proportion of agents in the shared state; Final share proportion is the primary outcome
def share_proportion(model):

    shared = sum(1 for a in model.agents if a.state == "shared")

    return shared / len(model.agents)

# Helper function to count total number of sharers
def num_shared(model):
    return sum(1 for a in model.agents if a.state == "shared")

# Helper function to compute the cumulative proportion of agents who have ever verified
# Per agent, verified is set once and never reset, so this grows over the run
def cumulative_verification_rate(model):
    return sum(1 for a in model.agents if a.verified) / len(model.agents)

# Compute cumulative proportion of agents who relied on the mimicry rule
def cumulative_mimicry_rate(model):
    return sum(1 for a in model.agents if a.mimicked) / len(model.agents)

# Compute average remaining cognitive budget
def average_budget(model):
    return sum(a.budget for a in model.agents) / len(model.agents)

# Share of agents who were exposed and faced a decision
def participation_rate(model):
    return sum(1 for a in model.agents if a.state != "unexposed") / len(model.agents)

# Indicate whether a cascade occurred
# Cascade = 1 if final share proportion >= cascade threshold, else 0
def cascade_indicator(model):

    if share_proportion(model) >= model.cascade_threshold:
        return 1
    else:
        return 0


class MisinformationModel(Model):

    """
    The model places one agent at every node of a social network (random or scale-free)
    Each agent has a cognitive budget, a credibility value, a cognitive capacity, and an exposure state
    A small set of seed agents start in the shared state and represent the source of one false video

    Credibility and cognitive capacity are separate attributes
    capacity_cred_corr controls whether trusted agents are also better able to verify false content

    One Mesa step processes all exposed agents with pending decisions in parallel
    Each exposed agent verifies if budget is enough; otherwise it applies the mimicry rule
    New sharers expose their unexposed neighbors at the end of the step
    All agents recover budget at the end of the step

    The model stops when no exposed agents remain or when the maximum step count is reached

    Note: defaults can be overridden in scripted runs or through the app.py GUI, which uses smaller demo values for visualization.
    """

    # Define initiatization
    def __init__(
        self,
        N=500,
        network_type="scale_free",
        credibility_corr="negative",
        verification_cost=3,
        mimicry_threshold=0.15,
        B0=6,
        recovery=0.5,
        num_seeds=5,
        seed_placement="random", # "random": uniform draw from all agents; "hubs": draw only from top 20% degree nodes
        max_steps=200,
        avg_degree=6,
        ba_attachment=3,
        c_H=0.8,
        c_L=0.2,
        capacity_cred_corr=1.0,   # correlation between cognitive capacity and credibility; +1 = fully coupled (capacity == credibility; baseline model); 
        # 0 = independent (trust does not signify competence); -1 = anticorrelated (the trusted agents are the least able to verify)
        cascade_threshold=0.25,
        seed=42,
    ):
        # Convert seed from GUI input into an integer
        if seed is not None:
            seed = int(seed)
        super().__init__(rng=seed)

        # Set model parameters
        self.current_step = 0
        self.running = True
        self.N = int(N)
        self.network_type = network_type
        self.credibility_corr = credibility_corr
        self.verification_cost = float(verification_cost)
        self.mimicry_threshold = float(mimicry_threshold)
        self.B0 = float(B0)
        self.recovery = float(recovery)
        self.num_seeds = int(num_seeds)
        self.seed_placement = seed_placement
        self.max_steps = int(max_steps)
        self.avg_degree = int(avg_degree)
        self.ba_attachment = int(ba_attachment)
        self.c_H = float(c_H)
        self.c_L = float(c_L)
        self.capacity_cred_corr = float(capacity_cred_corr)
        self.cascade_threshold = float(cascade_threshold)

        # Build the social network; both types are undirected
        if self.network_type == "random":
            p = self.avg_degree / (self.N - 1) # ER edge probability matched to average degree
            self.G = nx.erdos_renyi_graph(self.N, p, seed=seed)
        else: # scale_free (Barabási–Albert)
            self.G = nx.barabasi_albert_graph(self.N, self.ba_attachment, seed=seed)

        self.grid = NetworkGrid(self.G)

        # Identify hubs as nodes with degree at or above the 80th percentile ; ties at the boundary are all included as hubs
        degrees = dict(self.G.degree())
        threshold = np.percentile(list(degrees.values()), 80)
        hub_nodes = {node for node, d in degrees.items() if d >= threshold}

        # Collect model level outputs
        self.datacollector = DataCollector(
            model_reporters={
                "share_proportion": share_proportion,
                "cumulative_verification_rate": cumulative_verification_rate,
                "cumulative_mimicry_rate": cumulative_mimicry_rate,
                "average_budget": average_budget,
                "participation_rate": participation_rate,
                "step": lambda m: m.current_step,
            }
        )

        # Probability that capacity matches credibility
        p_match = (1.0 + self.capacity_cred_corr) / 2.0
        p_match = min(1.0, max(0.0, p_match))

        for node in self.G.nodes():
            is_hub = node in hub_nodes

            # Positive correlation: hubs are credible; Negative: hubs are not credible
            if self.credibility_corr == "positive":
                cred = self.c_H if is_hub else self.c_L
            else:
                cred = self.c_L if is_hub else self.c_H

            # Capacity matches or opposes credibility based on p_match
            cred_is_high = (cred == self.c_H)
            if self.random.random() < p_match:
                cap_is_high = cred_is_high         
            else:
                cap_is_high = not cred_is_high    
            capacity = self.c_H if cap_is_high else self.c_L

            agent = MisinformationAgent(self, cred, capacity, is_hub)
            self.grid.place_agent(agent, node)

        # Pick num_seeds agents and put them directly in the shared state
        # "random" draws uniformly from all agents; "hubs" draws only from top 20% degree nodes
        if self.seed_placement == "hubs":
            hub_agents = [a for a in self.agents if a.pos in hub_nodes]
            if len(hub_agents) >= self.num_seeds:
                seed_agents = self.random.sample(hub_agents, self.num_seeds)
            else:
                non_hubs = [a for a in self.agents if a.pos not in hub_nodes] # Edge case: fewer hubs than requested seeds
                seed_agents = list(hub_agents) + self.random.sample(non_hubs, self.num_seeds - len(hub_agents))
        else:  # "random"
            seed_agents = self.random.sample(list(self.agents), self.num_seeds)

        for a in seed_agents:
            a.state = "shared"

        # Seeds expose their unexposed neighbors so they can decide on step 1
        for a in seed_agents:
            for nb in self.get_neighbors(a):
                if nb.state == "unexposed":
                    nb.state = "exposed"

        # Initialize datacollector
        self.datacollector.collect(self)

    # get the list of neighboring agents for the given agent
    def get_neighbors(self, agent):
        return list(self.grid.get_neighbors(agent.pos, include_center=False))


    # Define one Mesa step
    # Synchronous update: exposed agents at start of step decide; new sharers expose neighbors at end of step
    # Stopping rule: no exposed agents pending, or max_steps reached
    def step(self):

        if not self.running:
            return

        if self.current_step >= self.max_steps:
            self.running = False
            return

        pending = [a for a in self.agents if a.state == "exposed"]

        if not pending:
            self.running = False
            return

        decisions = [(a, a.decide()) for a in pending] 

        # Apply all decisions simultaneously
        new_sharers = []
        for a, action in decisions:

            if action == "verify":
                a.budget -= self.verification_cost
                a.verified = True
                a.state = "did_not_share" 

            elif action == "mimic_share":
                a.mimicked = True
                a.state = "shared"
                new_sharers.append(a)

            else: 
                a.mimicked = True
                a.state = "did_not_share"

        # New sharers expose their unexposed neighbors; these decide next step
        for a in new_sharers:
            for nb in self.get_neighbors(a):
                if nb.state == "unexposed":
                    nb.state = "exposed"

        # All agents recover cognitive budget, but capped at initial B0
        for a in self.agents:
            a.budget = min(a.budget + self.recovery, self.B0)

        self.current_step += 1

        self.datacollector.collect(self)
