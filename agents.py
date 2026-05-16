from mesa import Agent

class MisinformationAgent(Agent):

    """
    Each agent occupies one node in a social network and represents one social media user
    Each agent has a credibility score, a cognitive budget, and an exposure state
    On each step, exposed agents with pending decisions either verify or mimic
    If the cognitive budget is enough, the agent verifies and (since the video is false) deos not share
    Otherwise the agent uses the credibility-weighted neighbor signal: shares if signal >= mimicry threshold
    Seed agents are placed in the shared state at initialization and skip the verification rule
    """

    # Initiate agent
    def __init__(self, model, credibility, is_hub):
        super().__init__(model)

        self.credibility = credibility # a number in [0, 1]
        self.is_hub = is_hub # True if agent is in top 20% by degree

        # Credibility-scaled heterogeneous initial budget: uniform on [0, B0 * (0.5 + 0.5 * credibility)]
        # Credibility plays two roles: it weights an agent's contribution to neighbors' mimicry signal, 
        # and it scales the upper bound of the agent's own initial cognitive budget. 
        # With c_H = 0.8 the upper bound is 0.9 * B0; with c_L = 0.2 it is 0.6 * B0
        # The random component preserves within-class heterogeneity so that budget-insufficient cases arise across a range of verification costs.
        self.budget = model.random.uniform(0, model.B0 * (0.5 + 0.5 * credibility))
        self.state = "unexposed" # unexposed/exposed/shared/did_not_share
        self.verified = False 
        self.mimicked = False 


    # One decision step for an exposed agent
    def decide(self):
        """
        Compute and return the agent's decision based on the current world state
        First applies the verification rule: if budget is enough, verify; 
        Otherwise applies the mimicry rule: compute credibility-weighted  share signal
        Returns one of: 'verify', 'mimic_share', 'mimic_not_share'
        Note: this only returns a decision; the model applies it later for synchronous update
        """

        # Verification rule: if budget >= cost, verify (and end up did_not_share since video is false)
        if self.budget >= self.model.verification_cost:
            return "verify"

        # Mimicry rule: compute credibility-weighted share signal
        neighbors = self.model.get_neighbors(self)

        total_cred = sum(n.credibility for n in neighbors) # sum of credibility over all neighbors

        # Edge case: no neighbors or all credibility is zero, signal = 0
        if not neighbors or total_cred == 0:
            signal = 0
        else:
            sharing_cred = sum(n.credibility for n in neighbors if n.state == "shared") # sum over sharing neighbors
            signal = sharing_cred / total_cred

        # Compare signal to the mimicry threshold
        if signal >= self.model.mimicry_threshold:
            return "mimic_share"
        else:
            return "mimic_not_share"
