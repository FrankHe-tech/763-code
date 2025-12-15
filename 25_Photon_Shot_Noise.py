# %% Imports
from __future__ import annotations
from qualibrate import QualibrationNode, NodeParameters
from quam_libs.components import QuAM
from quam_libs.macros import qua_declaration, readout_state
from quam_libs.lib.qua_datasets import convert_IQ_to_V
from quam_libs.lib.save_utils import fetch_results_as_xarray
from quam_libs.lib.fit import fit_oscillation_decay_exp
from qualang_tools.results import progress_counter, fetching_tool
from qualang_tools.loops import from_array
from qualang_tools.multi_user import qm_session
from qualang_tools.units import unit
from qm import SimulationConfig
from qm.qua import *  

import numpy as np
import matplotlib.pyplot as plt
from typing import Literal, Optional, List, Dict, Any


# %% Node parameters
class Parameters(NodeParameters):

    qubits: Optional[List[str]] = None
    num_averages: int = 200
    frequency_detuning_in_mhz: float = 1.0
    min_wait_time_in_ns: int = 16
    max_wait_time_in_ns: int = 4000
    num_time_points: int = 61
    log_or_linear_sweep: Literal["log", "linear"] = "linear"
    flux_point_joint_or_independent: Literal["joint", "independent"] = "independent"
    multiplexed: bool = False
    use_state_discrimination: bool = True

    manifolds: List[int] = [0, 1]
    chi_in_hz_override: Optional[float] = None 
    selection_chi_sign: int = 1  

    cavity_drive_op: str = "const"
    cavity_drive_amps: List[float] = [0.0, 0.02, 0.04, 0.06, 0.08]
    nbar_values: List[float] = [0.0, 0.2, 0.8, 1.8, 3.2]  

    kappa_1_per_us: float = 0.29
    kappa_tolerance_fraction: float = 0.15
    min_r2: float = 0.9

    selection_is_first_pi2: bool = True
    selection_pulse_op: str = "saturation" 
    selection_pi2_amp_scale: float = 1.0

    simulate: bool = False
    simulation_duration_ns: int = 6000
    timeout: int = 100
    load_data_id: Optional[int] = None

    update_state: bool = False


node = QualibrationNode(name="24_Photon_Shot_Noise", parameters=Parameters())


# %% Initialize QuAM / QOP
u = unit(coerce_to_integer=True)
machine = QuAM.load()
config = machine.generate_config()

if node.parameters.load_data_id is None:
    qmm = machine.connect()

if node.parameters.qubits is None or node.parameters.qubits == "":
    qubits = machine.active_qubits
else:
    qubits = [machine.qubits[q] for q in node.parameters.qubits]
num_qubits = len(qubits)

n_avg = node.parameters.num_averages

#idle time grid
if node.parameters.log_or_linear_sweep == "linear":
    idle_times = (
        np.linspace(
            node.parameters.min_wait_time_in_ns,
            node.parameters.max_wait_time_in_ns,
            node.parameters.num_time_points,
        )
        // 4
    ).astype(int)
else:
    idle_times = np.unique(
        np.geomspace(
            node.parameters.min_wait_time_in_ns,
            node.parameters.max_wait_time_in_ns,
            node.parameters.num_time_points,
        )
        // 4
    ).astype(int)

detuning_hz = int(1e6 * node.parameters.frequency_detuning_in_mhz)

manifolds = list(node.parameters.manifolds)

amps = np.array(node.parameters.cavity_drive_amps, dtype=float)
nbars = np.array(node.parameters.nbar_values, dtype=float)
if len(amps) != len(nbars):
    raise ValueError("cavity_drive_amps and nbar_values must have the same length.")

selection_is_first_pi2 = bool(node.parameters.selection_is_first_pi2)
selection_op = str(node.parameters.selection_pulse_op)
selection_amp_scale = float(node.parameters.selection_pi2_amp_scale)
chi_sign = int(node.parameters.selection_chi_sign)


# %% QUA program
with program() as psn_ramsey: 
    I, I_st, Q, Q_st, n, n_st = qua_declaration(num_qubits=num_qubits) 
    # per-qubit loop variables
    shot = [declare(int) for _ in range(num_qubits)] 
    t = [declare(int) for _ in range(num_qubits)]    
    sign = [declare(int) for _ in range(num_qubits)] 
    phi = [declare(fixed) for _ in range(num_qubits)]

    # outer scan variables
    m = declare(int)     # manifold index
    a = declare(fixed)   # cavity drive amplitude

    if node.parameters.use_state_discrimination:
        state = [declare(int) for _ in range(num_qubits)] 
        state_st = [declare_stream() for _ in range(num_qubits)] 

    flux_point = node.parameters.flux_point_joint_or_independent

    if node.parameters.multiplexed:
        for qb in qubits:
            machine.set_all_fluxes(flux_point=flux_point, target=qb)

    for i, qb in enumerate(qubits):
        if not node.parameters.multiplexed:
            machine.set_all_fluxes(flux_point=flux_point, target=qb)

        # chi in Hz from state unless overridden
        chi_hz = float(node.parameters.chi_in_hz_override) if node.parameters.chi_in_hz_override is not None else float(qb.chi)
        base_if = float(qb.xy.intermediate_frequency)

        with for_(shot[i], 0, shot[i] < n_avg, shot[i] + 1): 
            save(shot[i], n_st) 

            with for_(*from_array(m, manifolds)): 
                with for_(*from_array(a, amps)):
                    with for_each_(t[i], idle_times): 
                        with for_(*from_array(sign[i], [-1, 1])):  
                            with if_(sign[i] == 1): 
                                assign(phi[i], Cast.mul_fixed_by_int(detuning_hz * 1e-9, 4 * t[i]))  
                            with else_(): 
                                assign(phi[i], Cast.mul_fixed_by_int(-detuning_hz * 1e-9, 4 * t[i]))  

                            qb.align()

                            #select manifold by shifting qubit IF
                            selected_if = base_if - chi_sign * (m * chi_hz)
                            update_frequency(qb.xy.name, selected_if)  # noqa: F405

                            # selection pulse (narrowband)
                            play(selection_op * amp(selection_amp_scale), qb.xy.name) 

                            #if selection is NOT the first pi/2, do the standard x90 as first Ramsey pulse
                            if not selection_is_first_pi2:
                                qb.xy.play("x90")

                            qb.align()

                            #cavity drive during idle
                            align(qb.xy.name, qb.resonator.name)  
                            play(node.parameters.cavity_drive_op * amp(a), qb.resonator.name, duration=t[i]) 
                            wait(t[i], qb.xy.name) 

                            #second Ramsey pi/2 with virtual Z
                            qb.xy.frame_rotation_2pi(phi[i])
                            qb.xy.play("x90")

                            qb.align()
                            if node.parameters.use_state_discrimination:
                                readout_state(qb, state[i])
                                save(state[i], state_st[i]) 
                            else:
                                qb.resonator.measure("readout", qua_vars=(I[i], Q[i]))
                                save(I[i], I_st[i]) 
                                save(Q[i], Q_st[i]) 

                            qb.resonator.wait(machine.thermalization_time * u.ns)
                            reset_frame(qb.xy.name)  
                            update_frequency(qb.xy.name, base_if)  

        if not node.parameters.multiplexed:
            align()  

    with stream_processing(): 
        n_st.save("n")
        for i in range(num_qubits):
            if node.parameters.use_state_discrimination:
                state_st[i].buffer(2).buffer(len(idle_times)).buffer(len(amps)).buffer(len(manifolds)).average().save(
                    f"state{i+1}"
                )
            else:
                I_st[i].buffer(2).buffer(len(idle_times)).buffer(len(amps)).buffer(len(manifolds)).average().save(
                    f"I{i+1}"
                )
                Q_st[i].buffer(2).buffer(len(idle_times)).buffer(len(amps)).buffer(len(manifolds)).average().save(
                    f"Q{i+1}"
                )


# %% Simulate or execute
if node.parameters.simulate:
    simulation_config = SimulationConfig(duration=node.parameters.simulation_duration_ns * 4)
    job = qmm.simulate(config, psn_ramsey, simulation_config)

    samples = job.get_simulated_samples()
    fig, ax = plt.subplots(nrows=len(samples.keys()), sharex=True)
    for k, con in enumerate(samples.keys()):
        plt.subplot(len(samples.keys()), 1, k + 1)
        samples[con].plot()
        plt.title(con)
    plt.tight_layout()

    node.results = {"figure": plt.gcf()}
    node.machine = machine
    node.save()

elif node.parameters.load_data_id is None:
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        job = qm.execute(psn_ramsey)
        results = fetching_tool(job, ["n"], mode="live")
        while results.is_processing():
            n_val = results.fetch_all()[0]
            progress_counter(n_val, n_avg, start_time=results.start_time)


# %% Fetch dataset + analysis
if not node.parameters.simulate:
    if node.parameters.load_data_id is None:
        ds = fetch_results_as_xarray(
            job.result_handles,
            qubits,
            {"sign": [-1, 1], "time": idle_times, "amp": amps, "manifold": manifolds},
        )
        if not node.parameters.use_state_discrimination:
            ds = convert_IQ_to_V(ds, qubits)

        ds = ds.assign_coords({"time": (["time"], 4 * idle_times)})
        ds.time.attrs["long_name"] = "idle_time"
        ds.time.attrs["units"] = "ns"
    else:
        node = node.load_from_id(node.parameters.load_data_id)
        ds = node.results["ds"]

    # Choose signal for fitting and average the +/- sign
    if node.parameters.use_state_discrimination:
        data = ds.state.mean(dim="sign")
    else:
        data = ds.I.mean(dim="sign")

    # Fit Ramsey along time for each qubit, manifold, amp
    fit_da = fit_oscillation_decay_exp(data, "time") 

    # Convert to Dataset
    fit_ds = fit_da.to_dataset(name="fit")

    # T2* extraction
    tau_ns = 1.0 / fit_da.sel(fit_vals="decay")
    T2_us = 1e-3 * tau_ns
    invT2_per_us = 1.0 / T2_us

    T2_ds = T2_us.to_dataset(name="T2_star_us")
    invT2_ds = invT2_per_us.to_dataset(name="invT2_per_us")

    # Linear fit: invT2 vs nbar for each (qubit, manifold)
    summary: Dict[str, Any] = {"x_axis": nbars.tolist(), "x_label": "nbar", "per_qubit": {}}

    for qb in qubits:
        qname = qb.name
        summary["per_qubit"][qname] = {}

        for mval in manifolds:
            y = invT2_per_us.loc[qname].sel(manifold=mval).values.astype(float)
            x = nbars.astype(float)

            s, b = np.polyfit(x, y, deg=1)
            yhat = s * x + b

            ss_res = float(np.sum((y - yhat) ** 2))
            ss_tot = float(np.sum((y - np.mean(y)) ** 2)) if float(np.std(y)) > 0 else np.nan
            r2 = 1.0 - ss_res / ss_tot if (ss_tot and not np.isnan(ss_tot)) else np.nan

            kappa = float(node.parameters.kappa_1_per_us)
            tol = float(node.parameters.kappa_tolerance_fraction)
            slope_ok = abs(s - (kappa if mval == 0 else 3 * kappa)) <= tol * (kappa if mval == 0 else 3 * kappa)

            summary["per_qubit"][qname][f"manifold_{mval}"] = {
                "slope": float(s),
                "intercept": float(b),
                "r2": (None if np.isnan(r2) else float(r2)),
                "slope_ok_vs_kappa": bool(slope_ok),
            }

    #PLOT
    fig = plt.figure()
    ax = plt.gca()
    q0 = qubits[0].name if len(qubits) else "q"
    for mval in manifolds:
        y = invT2_per_us.loc[q0].sel(manifold=mval).values.astype(float)
        ax.plot(nbars, y, marker="o", linestyle="-", label=f"{q0}, N={mval}")
        s = summary["per_qubit"][q0][f"manifold_{mval}"]["slope"]
        b = summary["per_qubit"][q0][f"manifold_{mval}"]["intercept"]
        ax.plot(nbars, s * nbars + b, linestyle="--")

    ax.set_xlabel("n̄ (proxy)")
    ax.set_ylabel(r"$1/T_2^*$ (1/µs)")
    ax.set_title("Photon shot-noise dephasing proxy")
    ax.legend()
    plt.tight_layout()

    # Save results
    node.results = {
        "ds": ds,
        "fit_ds": fit_ds,
        "T2_star_us_ds": T2_ds,
        "invT2_per_us_ds": invT2_ds,
        "linear_fit_summary": summary,
        "figure": fig,
        "initial_parameters": node.parameters.model_dump(),
    }

    node.outcomes = {qb.name: "successful" for qb in qubits}
    node.machine = machine
    node.save()