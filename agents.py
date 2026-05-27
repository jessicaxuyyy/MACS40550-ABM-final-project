from mesa import Agent

class MisinformationAgent(Agent):

    """
    Each agent occupies one node in a social network and represents one social media user
    Each agent has a credibility score, a cognitive capacity, a cognitive budget, and an exposure state
    On each step, exposed agents with pending decisions either verify or mimic
    If the cognitive budget is enough, the agent verifies and (since the video is false) does not share
    Otherwise the agent uses the credibility-weighted neighbor signal: shares if signal >= mimicry threshold
    Seed agents are placed in the shared state at initialization and skip the verification rule

    Credibility and cognitive capacity are separate attributes:
    - credibility weights how much an agent's sharing counts toward its neighbors' mimicry signal (how much others trust this agent as a source)
    - capacity scales the upper bound of the agent's own initial cognitive budget (how able this agent is to pay the verification cost and detect that the video is false)
    The correlation between the two is controlled at the model level by capacity_cred_corr
    When capacity_cred_corr = +1, cognitive capacity fully tracks credibility, so this condition serves as the baseline credibility-coupled budget specification.
    """

    # Initiate agent
    def __init__(self, model, credibility, capacity, is_hub):
        super().__init__(model)

        self.credibility = credibility # a number in [0, 1]; the agent's contribution to neighbors' mimicry signal
        self.capacity = capacity # a number in [0, 1]; the agent's own initial cognitive budget
        self.is_hub = is_hub # True if agent is in top 20% by degree

        # Initial budget depends on capacity, not directly on credibility
        # capacity_cred_corr controls how closely trust and verification capacity align
        self.budget = model.random.uniform(0, model.B0 * (0.5 + 0.5 * capacity))
        self.state = "unexposed" # unexposed/exposed/shared/did_not_share
        self.verified = False 
        self.mimicked = False 


    # One decision step for an exposed agent
    def decide(self):
        """
        Compute and return the agent's decision based on the current world state
        First applies the verification rule: if budget is enough, verify; Otherwise applies the mimicry rule: compute credibility-weighted  share signal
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
