import solara
from model import MisinformationModel
from mesa.visualization import SolaraViz, make_space_component, make_plot_component
from mesa.visualization.components import AgentPortrayalStyle


# Create agent portrayal based on state and hub status
def agent_portrayal(agent):
    """
    Color of each agent = its current behavioral state
    Size of each agent = larger if hub (top 20% by degree), smaller otherwise
    Note: credibility is set at the model level using the c_H and c_L sliders and the correlation setting, 
    which determines whether hubs receive high or low credibility.
    """

    # Map a behavioral state to a color
    state_colors = {
        "unexposed": "#cccccc",
        "exposed": "#f1c40f",
        "shared": "#e74c3c",
        "did_not_share": "#2ecc71",
    }

    color = state_colors.get(agent.state, "#000000")

    # Hubs are drawn larger than non-hubs
    size = 80 if agent.is_hub else 30

    # Draw each agent as a circle on the network
    return AgentPortrayalStyle(color=color, marker="o", size=size)


# Define variable model parameters shown in the GUI
model_params = {
    "seed": {
        "type": "InputText",
        "value": 42,
        "label": "Random Seed",
    },
    "N": {
        "type": "SliderInt",
        "value": 100,
        "label": "Number of Agents (N)",
        "min": 50,
        "max": 1000,
        "step": 50,
    },
    "network_type": {
        "type": "Select",
        "value": "scale_free",
        "values": ["random", "scale_free"],
        "label": "Network Type",
    },
    "credibility_corr": {
        "type": "Select",
        "value": "negative",
        "values": ["positive", "negative"],
        "label": "Degree-Credibility Correlation",
    },
    "verification_cost": {
        "type": "SliderFloat",
        "value": 5,
        "label": "Verification Cost (C)",
        "min": 1,
        "max": 15,
        "step": 1,
    },
    "mimicry_threshold": {
        "type": "SliderFloat",
        "value": 0.20,
        "label": "Mimicry Threshold (M)",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
    "B0": {
        "type": "SliderFloat",
        "value": 10,
        "label": "Initial Cognitive Budget (B0)",
        "min": 0,
        "max": 20,
        "step": 1,
    },
    "recovery": {
        "type": "SliderFloat",
        "value": 0.5,
        "label": "Recovery Rate (rho)",
        "min": 0,
        "max": 5,
        "step": 0.5,
    },
    "num_seeds": {
        "type": "SliderInt",
        "value": 10,
        "label": "Number of Seeds (s)",
        "min": 1,
        "max": 50,
        "step": 1,
    },
    "seed_placement": {
        "type": "Select",
        "value": "random",
        "values": ["random", "hubs"],
        "label": "Seed Placement",
    },
    "c_H": {
        "type": "SliderFloat",
        "value": 0.8,
        "label": "High Credibility (c_H)",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
    "c_L": {
        "type": "SliderFloat",
        "value": 0.2,
        "label": "Low Credibility (c_L)",
        "min": 0.0,
        "max": 1.0,
        "step": 0.05,
    },
    "capacity_cred_corr": {
        "type": "SliderFloat",
        "value": 1.0,
        "label": "Capacity-Credibility Corr (+1 coupled / 0 independent / -1 anti)",
        "min": -1.0,
        "max": 1.0,
        "step": 0.25,
    },
    "avg_degree": {
        "type": "SliderInt",
        "value": 6,
        "label": "Random Network Avg Degree (k)",
        "min": 2,
        "max": 20,
        "step": 1,
    },
    "ba_attachment": {
        "type": "SliderInt",
        "value": 3,
        "label": "Scale-Free Attachment (m)",
        "min": 1,
        "max": 10,
        "step": 1,
    },
    "max_steps": {
        "type": "SliderInt",
        "value": 200,
        "label": "Maximum Step (T)",
        "min": 50,
        "max": 1000,
        "step": 50,
    },
}


# Define information shown in the GUI
def model_information(model):

    shared = sum(1 for a in model.agents if a.state == "shared")
    sp = shared / model.N
    cascade = "Yes" if sp >= model.cascade_threshold else "No"

    return solara.Markdown(
        f"""
        **Step:** {model.current_step}  
        **Share Proportion:** {sp:.3f}  
        **Cascade (>= 0.25):** {cascade}  
        **Maximum Step:** {model.max_steps}

        Legend: gray = unexposed, yellow = exposed, red = shared, green = did-not-share. Larger circles = hubs.
        """
    )


# The GUI uses smaller demo defaults so cascade dynamics are visible at small scale; These are passed explicitly here to override the model's own defaults
model = MisinformationModel(
    N=100,
    B0=10,
    mimicry_threshold=0.20,
    verification_cost=5,
    num_seeds=10,
)

# Display network in the GUI
space_component = make_space_component(agent_portrayal)

# Plot for share proportion over time
share_chart = make_plot_component("share_proportion")

# Plot for cumulative verification rate
verification_chart = make_plot_component("cumulative_verification_rate")

# Plot for cumulative mimicry rate
mimicry_chart = make_plot_component("cumulative_mimicry_rate")

# Plot for average remaining cognitive budget
budget_chart = make_plot_component("average_budget")

# Define other parts
page = SolaraViz(
    model,
    components=[space_component, share_chart, verification_chart, mimicry_chart, budget_chart, model_information,],
    model_params=model_params,
    name="Misinformation Diffusion Model",
)

# Return page
page
