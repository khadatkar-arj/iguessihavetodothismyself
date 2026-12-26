import json
import random
import streamlit as st
from streamlit_agraph import Config, Edge, Node, agraph

st.set_page_config(page_title="Multi-Depth Neural Rule Lab", layout="wide")


def clamp_weight_for_source(source_type: str, weight: float) -> float:
    """Enforce sign constraint based on presynaptic neuron type."""
    w = float(weight)
    if source_type == "excitatory":
        return max(0.0, min(2.0, w))
    return max(-2.0, min(0.0, w))


def sync_edge_signs() -> None:
    """Keep edge weights consistent with their source neuron's type."""
    neurons = st.session_state.neurons
    for edge in st.session_state.edges:
        src = neurons.get(edge["source"])
        if src:
            edge["weight"] = round(clamp_weight_for_source(src["type"], edge["weight"]), 3)


def init_blank_slate() -> None:
    """Initialize an empty network state."""
    if "initialized" in st.session_state:
        return
    st.session_state.neurons = {}
    st.session_state.edges = []
    st.session_state.step = 0
    st.session_state.history = []
    st.session_state.initialized = True


def reset_to_blank() -> None:
    """Clear all neurons, connections, and training history."""
    st.session_state.neurons = {}
    st.session_state.edges = []
    st.session_state.step = 0
    st.session_state.history = []


def export_setup_json() -> str:
    """Serialize current circuit setup and training state to JSON."""
    payload = {
        "version": 1,
        "neurons": st.session_state.neurons,
        "edges": st.session_state.edges,
        "step": st.session_state.step,
        "history": st.session_state.history,
    }
    return json.dumps(payload, indent=2)


def import_setup_from_dict(data: dict) -> tuple[bool, str]:
    """Validate and load a circuit dictionary into session_state."""
    if not isinstance(data, dict):
        return False, "JSON root must be an object."
    if "neurons" not in data or "edges" not in data:
        return False, "JSON must include 'neurons' and 'edges'."
    if not isinstance(data["neurons"], dict) or not isinstance(data["edges"], list):
        return False, "'neurons' must be a dictionary and 'edges' must be a list."

    cleaned_neurons: dict[str, dict] = {}
    for nid, info in data["neurons"].items():
        if not isinstance(nid, str) or not nid.strip() or not isinstance(info, dict):
            return False, f"Invalid neuron entry for '{nid}'."
        ntype = info.get("type", "excitatory")
        if ntype not in ("excitatory", "inhibitory"):
            return False, f"Neuron '{nid}' has invalid type '{ntype}'."

        cleaned_neurons[nid.strip()] = {
            "depth": int(info.get("depth", 0)),
            "type": ntype,
            "activation": float(max(0.0, min(1.0, info.get("activation", 0.0)))),
            "threshold": float(max(0.1, min(0.9, info.get("threshold", 0.5)))),
        }

    cleaned_edges: list[dict] = []
    for edge in data["edges"]:
        if not isinstance(edge, dict):
            return False, "Each edge must be an object."
        src = edge.get("source")
        tgt = edge.get("target")
        if src not in cleaned_neurons or tgt not in cleaned_neurons or src == tgt:
            continue
        src_type = cleaned_neurons[src]["type"]
        w = round(clamp_weight_for_source(src_type, edge.get("weight", 0.0)), 3)
        cleaned_edges.append({"source": src, "target": tgt, "weight": w})

    st.session_state.neurons = cleaned_neurons
    st.session_state.edges = cleaned_edges
    st.session_state.step = int(data.get("step", 0))
    history = data.get("history", [])
    st.session_state.history = history if isinstance(history, list) else []
    sync_edge_signs()
    return True, "Setup loaded successfully."


def add_or_edit_neuron(
    neuron_id: str,
    depth: int,
    neuron_type: str,
    activation: float = 0.0,
    threshold: float = 0.5,
) -> None:
    """Add or update a neuron and clamp its outgoing weights."""
    clean_id = neuron_id.strip()
    if not clean_id:
        return
    st.session_state.neurons[clean_id] = {
        "depth": int(depth),
        "type": neuron_type,
        "activation": float(activation),
        "threshold": float(threshold),
    }
    sync_edge_signs()


def remove_neuron(neuron_id: str) -> None:
    """Delete a neuron and any edges attached to it."""
    if neuron_id in st.session_state.neurons:
        del st.session_state.neurons[neuron_id]
    st.session_state.edges = [
        e for e in st.session_state.edges if e["source"] != neuron_id and e["target"] != neuron_id
    ]


def add_or_update_edge(source: str, target: str, weight: float) -> None:
    """Add or update a directed edge using the source neuron's allowed sign."""
    if source == target or source not in st.session_state.neurons or target not in st.session_state.neurons:
        return
    src_type = st.session_state.neurons[source]["type"]
    clamped = round(clamp_weight_for_source(src_type, weight), 3)

    for edge in st.session_state.edges:
        if edge["source"] == source and edge["target"] == target:
            edge["weight"] = clamped
            return

    st.session_state.edges.append(
        {"source": source, "target": target, "weight": clamped}
    )


def remove_edge(source: str, target: str) -> None:
    """Delete a directed connection between two neurons."""
    st.session_state.edges = [
        e for e in st.session_state.edges if not (e["source"] == source and e["target"] == target)
    ]


def propagate_and_train(rule: str, lr: float, input_boost: float) -> None:
    """Propagate activations across depth layers and update weights and thresholds."""
    neurons = st.session_state.neurons
    edges = st.session_state.edges
    if not neurons:
        return

    depths = sorted({info["depth"] for info in neurons.values()})

    # Drive input neurons at depth 0
    for info in neurons.values():
        if info["depth"] == 0:
            jitter = random.uniform(-0.1, 0.1)
            info["activation"] = round(
                max(0.0, min(1.0, info["activation"] * 0.5 + input_boost + jitter)), 3
            )

    # Propagate forward from shallowest depth to deeper depths
    for d in depths[1:]:
        layer_nodes = [nid for nid, info in neurons.items() if info["depth"] == d]
        for target_id in layer_nodes:
            incoming = sum(
                neurons[e["source"]]["activation"] * e["weight"]
                for e in edges
                if e["target"] == target_id and e["source"] in neurons
            )
            thresh = neurons[target_id]["threshold"]
            raw = incoming - thresh
            act = 1.0 / (1.0 + (2.71828 ** (-4.0 * raw)))
            neurons[target_id]["activation"] = round(float(act), 3)

    # Update weights and optional thresholds according to the selected rule
    for e in edges:
        src = neurons.get(e["source"])
        tgt = neurons.get(e["target"])
        if not src or not tgt:
            continue

        pre = src["activation"]
        post = tgt["activation"]

        if rule == "Hebbian (Fire Together, Wire Together)":
            delta = lr * pre * post - 0.02 * lr * e["weight"]
        elif rule == "Anti-Hebbian / Decay":
            delta = -lr * pre * post - 0.03 * lr * e["weight"]
        else:  # "Competitive / Threshold Homeostasis"
            delta = lr * pre * (post - 0.5)
            tgt["threshold"] = round(
                max(0.1, min(0.9, tgt["threshold"] + 0.2 * lr * (post - 0.3))), 3
            )

        e["weight"] = round(clamp_weight_for_source(src["type"], e["weight"] + delta), 3)

    st.session_state.step += 1
    inh_count = sum(1 for n in neurons.values() if n["type"] == "inhibitory")
    avg_w = round(sum(e["weight"] for e in edges) / len(edges), 3) if edges else 0.0
    avg_a = round(sum(n["activation"] for n in neurons.values()) / len(neurons), 3)
    st.session_state.history.append(
        {
            "step": st.session_state.step,
            "mean_activation": avg_a,
            "mean_weight": avg_w,
            "inhibitory_neurons": inh_count,
        }
    )


def build_agraph_elements() -> tuple[list[Node], list[Edge]]:
    """Build streamlit-agraph Node and Edge objects from current session state."""
    nodes: list[Node] = []

    for nid, info in st.session_state.neurons.items():
        d = info["depth"]
        is_inh = info["type"] == "inhibitory"
        tag = "INH" if is_inh else "EXC"
        color = "#e11d48" if is_inh else "#0284c7"
        size = 18 + int(info["activation"] * 18)
        label = f"{nid} [{tag} D{d}]\nact={info['activation']:.2f} | th={info['threshold']:.2f}"
        nodes.append(Node(id=nid, label=label, size=size, color=color))

    edges: list[Edge] = []
    for e in st.session_state.edges:
        w = e["weight"]
        edge_color = "#dc2626" if w < 0 else "#16a34a"
        edges.append(
            Edge(
                source=e["source"],
                target=e["target"],
                label=f"{w:+.2f}",
                color=edge_color,
            )
        )

    return nodes, edges


init_blank_slate()

if "import_status" not in st.session_state:
    st.session_state.import_status = None

st.title("Multi-Depth Neural Rule Lab (Blank Slate)")

left_col, right_col = st.columns([1.1, 2.5], gap="large")

with left_col:
    st.subheader("0. Export / Import Setup")
    st.download_button(
        label="Export Setup (JSON)",
        data=export_setup_json(),
        file_name="neural_circuit_setup.json",
        mime="application/json",
        use_container_width=True,
    )

    uploaded_file = st.file_uploader("Import Setup (JSON)", type=["json"], key="setup_uploader")
    if uploaded_file is not None:
        file_sig = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get("last_imported_sig") != file_sig:
            try:
                parsed = json.loads(uploaded_file.getvalue().decode("utf-8"))
                ok, msg = import_setup_from_dict(parsed)
                st.session_state.last_imported_sig = file_sig
                st.session_state.import_status = ("success" if ok else "error", msg)
            except Exception as exc:
                st.session_state.last_imported_sig = file_sig
                st.session_state.import_status = ("error", f"Could not read JSON: {exc}")

    if st.session_state.import_status:
        kind, msg = st.session_state.import_status
        if kind == "success":
            st.success(msg)
        else:
            st.error(msg)

    st.divider()
    st.subheader("1. Training Rule")
    rule = st.selectbox(
        "Rule applied each step",
        [
            "Hebbian (Fire Together, Wire Together)",
            "Anti-Hebbian / Decay",
            "Competitive / Threshold Homeostasis",
        ],
    )
    lr = st.slider("Learning rate", 0.01, 0.50, 0.15, 0.01)
    input_boost = st.slider("Depth-0 input drive", 0.0, 1.0, 0.4, 0.05)

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Step x1", use_container_width=True):
            propagate_and_train(rule, lr, input_boost)
    with b2:
        if st.button("Step x10", use_container_width=True):
            for _ in range(10):
                propagate_and_train(rule, lr, input_boost)
    with b3:
        if st.button("Clear All", use_container_width=True):
            reset_to_blank()

    st.divider()
    st.subheader("2. Add or Edit Neuron")
    with st.form("add_neuron_form", clear_on_submit=True):
        new_id = st.text_input("Neuron ID", placeholder="e.g., S1 or M1")
        new_type = st.selectbox("Neuron type", ["excitatory", "inhibitory"])
        new_depth = st.number_input("Depth layer", min_value=0, max_value=6, value=0, step=1)
        new_act = st.slider("Initial activation", 0.0, 1.0, 0.2, 0.05)
        new_th = st.slider("Threshold", 0.1, 0.9, 0.5, 0.05)
        if st.form_submit_button("Save Neuron"):
            add_or_edit_neuron(new_id, new_depth, new_type, new_act, new_th)

    neuron_ids = list(st.session_state.neurons.keys())
    if neuron_ids:
        with st.expander("Remove Neuron"):
            del_nid = st.selectbox("Select neuron to remove", neuron_ids, key="del_neuron_select")
            if st.button("Delete Neuron", use_container_width=True):
                remove_neuron(del_nid)

    st.divider()
    st.subheader("3. Add or Edit Connection")
    if len(neuron_ids) >= 2:
        with st.form("add_edge_form"):
            src_id = st.selectbox("From (source)", neuron_ids, index=0)
            tgt_id = st.selectbox("To (target)", neuron_ids, index=min(1, len(neuron_ids) - 1))
            weight_val = st.slider("Connection weight", -2.0, 2.0, 0.5, 0.05)
            st.caption("Excitatory sources clamp weights to 0.0..2.0; inhibitory sources clamp to -2.0..0.0.")
            if st.form_submit_button("Save Connection"):
                add_or_update_edge(src_id, tgt_id, weight_val)
    else:
        st.caption("Add at least two neurons to create connections.")

    if st.session_state.edges:
        edge_labels = [f"{e['source']} -> {e['target']} ({e['weight']:+.2f})" for e in st.session_state.edges]
        with st.expander("Remove Connection"):
            selected_edge_idx = st.selectbox(
                "Select connection to remove",
                options=range(len(edge_labels)),
                format_func=lambda idx: edge_labels[idx],
                key="del_edge_select",
            )
            if st.button("Delete Connection", use_container_width=True):
                chosen = st.session_state.edges[selected_edge_idx]
                remove_edge(chosen["source"], chosen["target"])

with right_col:
    exc_count = sum(1 for n in st.session_state.neurons.values() if n["type"] == "excitatory")
    inh_count = len(st.session_state.neurons) - exc_count

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Training Steps", st.session_state.step)
    m2.metric("Excitatory", exc_count)
    m3.metric("Inhibitory", inh_count)
    m4.metric("Connections", len(st.session_state.edges))

    if st.session_state.neurons:
        nodes, edges = build_agraph_elements()
        config = Config(
            width="100%",
            height=520,
            directed=True,
            physics=True,
            hierarchical=True,
        )
        agraph(nodes=nodes, edges=edges, config=config)
    else:
        st.info("Blank slate ready. Add neurons on the left or import a saved JSON setup.")

    if st.session_state.history:
        st.subheader("Training Trajectory")
        st.dataframe(st.session_state.history[-15:], use_container_width=True)
right_col.divider()
right_col.subheader("Basic Boolean Network")
right_col.write(r"1. AND Gate (2 Inputs -> 1 Output)Nodes: A (depth 0, excitatory), B (depth 0, excitatory), OUT_AND (depth 1, excitatory, threshold $\theta \approx 0.8$).Edges: A -> OUT_AND (w = +0.6), B -> OUT_AND (w = +0.6).Why it works: One active input gives $s = 0.6 < 0.8$ (stays low); both active inputs give $s = 1.2 > 0.8$ (turns high).2. OR Gate (2 Inputs -> 1 Output)Nodes: A (depth 0, excitatory), B (depth 0, excitatory), OUT_OR (depth 1, excitatory, threshold $\theta \approx 0.4$).Edges: A -> OUT_OR (w = +0.6), B -> OUT_OR (w = +0.6).Why it works: Neither active gives $s = 0.0 < 0.4$ (low); either or both active gives $s \ge 0.6 > 0.4$ (turns high).3. NOT Inverter (1 Input -> 1 Output)Nodes: A (depth 0, excitatory), INH_A (depth 1, inhibitory, threshold $\theta \approx 0.4$), OUT_NOT (depth 2, excitatory, threshold $\theta \approx 0.2$ with a tonic drive or baseline input).Simpler two-node trick in your app: Make OUT_NOT sit at depth 1 with threshold $\theta \approx 0.2$, and add an always-on excitatory bias source BIAS (depth 0, activation 1.0, edge BIAS -> OUT_NOT with w = +0.5) plus A (depth = 0) connected via an inhibitory relay or negative/inhibitory path:Without input A, BIAS drives OUT_NOT above threshold (high).With input A active, an inhibitory neuron INH_1 (depth 1, inhibitory, A -> INH_1 with w = +0.6, threshold $\theta = 0.3$) fires and sends INH_1 -> OUT_NOT (w = -0.8), pulling OUT_NOT below threshold (low).")
st.divider()

with st.expander("Math & Model Details"):
    st.markdown(
        """
### 1. Depth Ordering & Input Drive
* Each neuron $i$ belongs to a non-negative integer depth $d_i$ (`0`, `1`, `2`, ...).
* Neurons at depth $0$ update from their previous activation, the slider drive $I_{\\text{boost}}$, and small random jitter $\\epsilon \\sim U(-0.1, 0.1)$, clamped to $[0, 1]$.

### 2. Activation Function ($d > 0$)
For a target neuron $j$ at depth $d$ greater than $0$, total weighted input is:

$$s_j = \\sum_{i \\to j} a_i w_{ij}$$

Its updated activation $a_j \\in (0, 1)$ uses a steep logistic function centered around threshold $\\theta_j$:

$$a_j = \\frac{1}{1 + e^{-4(s_j - \\theta_j)}}$$

### 3. Excitatory vs. Inhibitory Sign Constraints
* **Excitatory source:** Outgoing weights are clamped to $[0.0, 2.0]$.
* **Inhibitory source:** Outgoing weights are clamped to $[-2.0, 0.0]$.

### 4. Weight & Threshold Update Rules
Let $\\eta$ be the learning rate, $a_{\\text{pre}}$ the source activation, and $a_{\\text{post}}$ the target activation:

* **Hebbian:** $\\Delta w_{ij} = \\eta a_{\\text{pre}} a_{\\text{post}} - 0.02 \\eta w_{ij}$ (co-active pairs strengthen, with mild weight decay).
* **Anti-Hebbian / Decay:** $\\Delta w_{ij} = -\\eta a_{\\text{pre}} a_{\\text{post}} - 0.03 \\eta w_{ij}$ (suppresses co-active pairs and decays weights).
* **Competitive / Threshold Homeostasis:** $\\Delta w_{ij} = \\eta a_{\\text{pre}} (a_{\\text{post}} - 0.5)$ and $\\theta_j \\leftarrow \\text{clip}(\\theta_j + 0.2 \\eta (a_{\\text{post}} - 0.3), 0.1, 0.9)$ (adjusts thresholds to keep activity regulated).
        """
    )