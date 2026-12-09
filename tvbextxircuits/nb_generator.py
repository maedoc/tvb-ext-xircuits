# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

import importlib
import json
import os
import sys
import nbformat
from tvb.simulator.integrators import HeunDeterministic
from tvb.simulator.models.oscillator import Generic2dOscillator

import tvbextxircuits.utils as _tvb_utils
from xai_components.base_tvb import ComponentWithWidget, ComponentWithViewer
from xai_components.utils import normalize_xircuits_stem, strip_literal_quotes

from xai_components.logger.builder import get_logger
from pathlib import Path

LOGGER = get_logger(__name__)
IS_WINDOWS = sys.platform.startswith('win')
NOTEBOOKS_DIR = 'TVB_generated_notebooks'

MODEL_CONFIG_FILE_PREFIX = 'model'


class ModelConfigLoader(object):

    def __init__(self, xircuits_id):
        self.model_configs_folder = os.path.join(NOTEBOOKS_DIR, xircuits_id)

    def load_configs(self):
        all_model_config_files = self._find_model_config_files()

        if all_model_config_files is False:
            return False

        json_result = dict()
        for filename in all_model_config_files:
            json_entry = self._read_model_config_file(filename)
            json_result.update(json_entry)
            self._remove_file(filename)

        return json_result

    def _find_model_config_files(self):
        if not os.path.exists(self.model_configs_folder):
            return False

        all_files = os.listdir(self.model_configs_folder)
        all_model_config_files = [file for file in all_files if file.startswith(MODEL_CONFIG_FILE_PREFIX)]

        if len(all_model_config_files) == 0:
            return False

        return all_model_config_files

    def _read_model_config_file(self, filename):
        # TODO: better processing of filename
        model_id = filename[len(MODEL_CONFIG_FILE_PREFIX) + 1:].split('.')[0]

        model_name = 'model'
        model_params_json = dict()
        with open(os.path.join(self.model_configs_folder, filename)) as f:
            model_config_json = json.load(f)
            for param_name, param_val in list(model_config_json.values())[0].items():
                if param_name == 'model':
                    model_name = param_val
                    continue
                param_entry = {
                    param_name: {'name': param_name, 'value': param_val[0], 'type': type(param_val[0]).__name__}}
                model_params_json.update(param_entry)

        return {
            model_name: {
                "id": model_id,
                "params": model_params_json
            }
        }

    def _remove_file(self, filename):
        os.remove(os.path.join(self.model_configs_folder, filename))
        if len(os.listdir(self.model_configs_folder)) == 0:
            os.rmdir(self.model_configs_folder)


class NotebookFactory(object):

    @staticmethod
    def get_notebook_for_component(component_name, component_id, component_path, component_inputs, xircuits_id, xircuits_filename):
        component_class = determine_component_class(component_name, component_path)

        if component_class is None:
            return None

        if not issubclass(component_class, (ComponentWithWidget, ComponentWithViewer)):
            return None

        name = component_class.__name__
        if name.startswith('StoreResults'):
            return TimeSeriesNotebookGenerator(component_class, component_id, component_inputs).get_notebook()
        elif name == 'OnlineSimulationBank':
            return SimulationBankSbiNotebookGenerator(
                component_class, component_id, component_inputs, xircuits_filename=xircuits_filename
            ).get_notebook()
        elif name == 'TrainPosteriorCDE':
            return CdeTrainingLossNotebookGenerator(
                component_class, component_id, component_inputs, xircuits_filename=xircuits_filename
            ).get_notebook()
        elif name == 'CalibratePosterior':
            return CalibrationReportNotebookGenerator(
                component_class, component_id, component_inputs, xircuits_filename=xircuits_filename
            ).get_notebook()
        elif name == 'InferPosterior':
            return PosteriorResultNotebookGenerator(
                component_class, component_id, component_inputs, xircuits_filename=xircuits_filename
            ).get_notebook()
        elif name.startswith('SamplePosterior'):
            return SamplePosteriorVbiNotebookGenerator(component_class, component_id, component_inputs, xircuits_filename = xircuits_filename).get_notebook()
        elif name.startswith('SimulationRunner'):
            return TimeSeriesVbiNotebookGenerator(component_class, component_id, component_inputs, xircuits_filename = xircuits_filename).get_notebook()
        return PhasePlaneNotebookGenerator(component_class, component_id, component_inputs, xircuits_id = xircuits_id).get_notebook()

    @staticmethod
    def store(notebook, component_name, xircuits_id):
        file_name = f'{component_name}_widget.ipynb'

        base_dir_web = _tvb_utils.get_base_dir_web()

        notebook_dir = os.path.join(base_dir_web, NOTEBOOKS_DIR, xircuits_id)
        if not os.path.exists(notebook_dir):
            os.makedirs(notebook_dir, exist_ok=True)

        path = os.path.join(notebook_dir, file_name)

        with open(path, 'w') as f:
            nbformat.write(notebook, f)
            
        LOGGER.info(f'Writing notebook complete at path: {path}')

        base_dir_kernel = _tvb_utils.get_base_dir_kernel()

        return_path = str(Path(path).relative_to(Path(base_dir_kernel)))

        if IS_WINDOWS:
            windows_expanded_path = return_path.replace("\\", "/")
            LOGGER.info(f'Storing notebook on Windows at path: {windows_expanded_path}')
            return windows_expanded_path

        return return_path


class NotebookGenerator(object):

    def __init__(self, component_class, component_id, component_inputs, xircuits_id=None, xircuits_filename=None):
        self.component_class = component_class
        self.component_id = component_id
        self.component_inputs = component_inputs
        self.xircuits_id = xircuits_id
        self.xircuits_filename = xircuits_filename

        if not os.path.exists(NOTEBOOKS_DIR):
            os.mkdir(NOTEBOOKS_DIR)

        self.notebook = nbformat.v4.new_notebook()

    def get_notebook(self):
        raise NotImplementedError

    def add_code_cell(self, code):
        self._add_cell(nbformat.v4.new_code_cell(code, metadata={'editable': self.edit_cell(), 'deletable': False}))

    def add_markdown_cell(self, text):
        self._add_cell(nbformat.v4.new_markdown_cell(text))

    def _add_cell(self, cell):
        self.notebook['cells'].append(cell)

    def edit_cell(self):
        return False


class TimeSeriesNotebookGenerator(NotebookGenerator):

    def get_notebook(self):
        title = f"""# Interactive viewer for time series"""
        self.add_markdown_cell(title)

        intro = f"#### Run the cell below in order to display the TimeSeriesBrowser widget\n" \
                f"#### It will allow you to browse through the EBRAINS Drive and view the time series from there\n" \
                f"*This widget supports the display of a single time series at a time. If you want to visualize more " \
                f"time series in parallel, please duplicate the cell below to generate new widgets"

        self.add_markdown_cell(intro)
        code = self.time_series_widget()
        self.add_code_cell(code)

        return self.notebook

    def time_series_widget(self):
        code = "%matplotlib widget\n" \
               "\n" \
               "from tvbwidgets.api import TimeSeriesBrowser\n" \
               "from IPython.core.display_functions import display\n" \
               "\n" \
               "tsw = TimeSeriesBrowser({0})\n" \
               "display(tsw)"

        inputs_str = self._prepare_component_inputs()
        return code.format(inputs_str)

    def _prepare_component_inputs(self):
        collab_name = self.component_inputs.get('collab_name')
        if collab_name is None:
            return ''

        folder_path = self.component_inputs.get('folder_path')
        return f"'{collab_name}', '{folder_path}'"


class PhasePlaneNotebookGenerator(NotebookGenerator):

    def get_notebook(self):
        title = f"""# Interactive setup for {self.component_class.__name__} model"""
        self.add_markdown_cell(title)

        intro = f"#### Run the cell below in order to display the Phase Plane\n" \
                f"#### Export the model configuration to add it in the Xircuits diagram\n" \
                f"*Some select fields in the Phase Plane are meant to be disabled in this context"
        self.add_markdown_cell(intro)

        inputs_dict = self._prepare_component_inputs()

        export_filename = f"{MODEL_CONFIG_FILE_PREFIX}_{self.component_id}"

        LOGGER.info(f'Exporting path for model: {export_filename}')

        code = PhasePlaneNotebookGenerator.phase_plane(inputs_dict, model=self.component_class().tvb_ht_class,
                                                       export_filename=export_filename)
        self.add_code_cell(code)
        return self.notebook

    @staticmethod
    def phase_plane(inputs_dict, model=Generic2dOscillator, integrator=HeunDeterministic, export_filename=None):
        code = "%matplotlib widget\n" \
               "\n" \
               "import numpy\n" \
               "from tvb.simulator.lab import models, integrators\n" \
               "from tvbwidgets.api import PhasePlaneWidget\n" \
               "from IPython.core.display_functions import display\n" \
               "\n" \
               "w = PhasePlaneWidget(model=models.{0}(**{2}), integrator=integrators.{1}());\n" \
               "w.export_filename = r'{3}' \n" \
               "w.disable_model_dropdown = True \n" \
               "w.disable_export_dropdown = True \n" \
               "display(w.get_widget());"
        return code.format(model.__name__, integrator.__name__, inputs_dict, export_filename)

    def _prepare_component_inputs(self):
        inputs_str = "{"
        param_str = "'{}': {}, "
        for key, val in self.component_inputs.items():
            if type(val) is str:
                if val.startswith('numpy'):
                    inputs_str += param_str.format(key, val)
                elif val in ('True', 'False'):
                    inputs_str += param_str.format(key, f"numpy.array([{bool(val)}])")
                elif val.startswith("'"):
                    inputs_str += param_str.format(key, f"[{val}]")
                elif val.startswith('"'):
                    val = val.replace('"', "'")
                    inputs_str += param_str.format(key, f"[{val}]")
                else:
                    inputs_str += param_str.format(key, f"numpy.array([{val}])")
            else:
                inputs_str += param_str.format(key, f"numpy.array([{val}])")
        return inputs_str + '}'


class SamplePosteriorVbiNotebookGenerator(NotebookGenerator):

    def get_notebook(self):
        title = "# Posterior Pairplot"
        self.add_markdown_cell(title)

        intro = "#### Run the cell below to plot marginals and pairwise marginals of the posterior samples.\n" \
                "Each of the diagonal plots can be interpreted as a 1D-marginal of the distribution that the samples " \
                "were drawn from. Each upper-diagonal plot can be interpreted as a 2D-marginal of the distribution.\n" \
                "\n" \
                "*In case of a remote run, please download the `output_hpc_<xircuits_filename>` folder from the job " \
                "artifacts using tvb-ext-unicore extension and update the paths to `samples.pt` and `theta.pt` " \
                "accordingly."

        self.add_markdown_cell(intro)
        code = self.sample_posterior()
        self.add_code_cell(code)

        return self.notebook

    def sample_posterior(self):
        code = "from sbi.analysis import pairplot\n" \
               "import matplotlib.pyplot as plt\n" \
               "import torch\n" \
               "\n" \
               "limits = [[i, j] for i, j in zip({prior_min}, {prior_max})]\n" \
               "samples = torch.load('{samples_path}', weights_only=True)\n" \
               "theta = torch.load('{theta_path}', weights_only=True)\n" \
               "theta_true = theta[0,:]\n" \
               "fig, ax = pairplot(samples, limits=limits, figsize=(5, 5),\n" \
               "                   points=theta_true, labels={labels},\n"\
               "                   upper='kde', diag='kde',\n"\
               "                   fig_kwargs=dict(\n"\
               "                       points_offdiag=dict(marker='*', markersize=10),\n"\
               "                       points_colors=['g']),\n" \
               "                   diag_kwargs={{'mpl_kwargs': {{'color': 'r'}}}},\n"\
               "                   upper_kwargs={{'mpl_kwargs': {{'cmap': 'Blues'}}}},)\n" \
               "\n" \
               "ax[0,0].tick_params(labelsize=14)\n" \
               "ax[0,0].margins(y=0)\n" \
               "plt.tight_layout()"

        inputs = self._prepare_component_inputs()
        return code.format(**inputs)

    def _prepare_component_inputs(self):
        base_root = os.path.join(_tvb_utils.get_base_dir_web(), "output")
        output_dir = os.path.join(base_root, "output" + f"_{self.xircuits_filename}")

        # Defaults in case file is missing or in case of a remote run
        prior_min = []
        prior_max = []
        theta_names = []

        priors_path = os.path.join(output_dir, "priors.json")
        try:
            with open(priors_path, 'r', encoding="utf-8") as f:
                data = json.load(f)
            prior_min = data['prior_min']
            prior_max = data['prior_max']
            theta_names = data['theta_names']
        except OSError:
            LOGGER.info(f"Could not load priors from {priors_path}")

        samples = os.path.join(output_dir, "samples.pt").replace("\\", "/") if IS_WINDOWS \
            else os.path.join(output_dir, "samples.pt")

        theta = os.path.join(output_dir, "theta.pt").replace("\\", "/") if IS_WINDOWS \
            else os.path.join(output_dir, "theta.pt")

        return {
            "prior_min": prior_min,
            "prior_max": prior_max,
            "labels": theta_names,
            "samples_path": samples,
            "theta_path": theta,
        }

    def edit_cell(self):
        return True

class TimeSeriesVbiNotebookGenerator(NotebookGenerator):

    def get_notebook(self):
        title = "# Time Series Viewer"
        self.add_markdown_cell(title)

        intro = "#### This notebook helps you visualize the time series produced by a simulation run.\n" \
                "By modifying the code cell below, you can choose which cached simulation output to load and display.\n" \
                "\n" \
                "*In case of a remote run, please download the `output_hpc_<xircuits_filename>` folder from the job " \
                "artifacts using tvb-ext-unicore extension and update the paths to `simulation_data.npz` and " \
                "`model_params.npz` accordingly.\n" \
                "\n"

        self.add_markdown_cell(intro)
        plot_funct = self.vbi_plot_funct()
        self.add_code_cell(plot_funct)
        code = self.plot_timeseries()
        self.add_code_cell(code)
        self.add_code_cell(self.plot_from_batched_simulations())
        self.add_code_cell(self.plot_single_simulation())

        return self.notebook

    @staticmethod
    def vbi_plot_funct():
        code = "from scipy import signal\n" \
               "\n" \
               "# The plotting helper is included inline for now, it will be replaced in the future.\n" \
               "def plot_ts_pxx_jr(data, par, ax, method='welch', **kwargs):\n" \
               "    tspan = data['t']\n" \
               "    y = data['x']\n" \
               "    ax[0].plot(tspan, y.T, label='y1 - y2', **kwargs)\n" \
               "\n" \
               "    if method == 'welch':\n" \
               "        freq, pxx = signal.welch(y, 1000/par['dt'], nperseg=y.shape[1]//2)\n" \
               "    else:\n" \
               "        freq, pxx = fft_signal(y, tspan / 1000)\n" \
               "    ax[1].plot(freq, pxx.T, **kwargs)\n" \
               "    ax[1].set_xlim(0, 50)\n" \
               "    ax[1].set_xlabel('frequency [Hz]')\n" \
               "    ax[0].set_xlabel('time [ms]')\n" \
               "    ax[0].set_ylabel('y1-y2')\n" \
               "    ax[0].margins(x=0)\n" \
               "    plt.tight_layout()\n"

        return code

    def plot_timeseries(self):
        code = "import matplotlib.pyplot as plt\n" \
               "import numpy as np\n" \
               "from xai_components.serialization import *\n" \
               "\n" \
               "data = np.load('{data_path}')\n" \
               "params = load_params_npz('{params_path}')\n"

        inputs = self._prepare_component_inputs()
        return code.format(**inputs)

    @staticmethod
    def plot_from_batched_simulations():
        code = "# Run this cell for CuPy backend: the saved file contains all simulations in one batch.\n" \
               "ts0 = data['x'][:, :, 0].T\n" \
               "data0 = {'t': data['t'], 'x': ts0}\n" \
               "fig, ax = plt.subplots(1, 2, figsize=(10, 3))\n" \
               "plot_ts_pxx_jr(data0, params, ax, alpha=0.6, lw=1)\n" \
               "plt.tight_layout()\n"
        return code

    @staticmethod
    def plot_single_simulation():
        code = "# Run this cell for C++/Numba backend: the saved file contains one simulation only.\n" \
               "fig, ax = plt.subplots(1, 2, figsize=(10, 3))\n" \
               "plot_ts_pxx_jr(data, params, ax, alpha=0.6, lw=1)\n" \
               "plt.tight_layout()\n"
        return code

    def _prepare_component_inputs(self):
        base_root = os.path.join(_tvb_utils.get_base_dir_web(), "output")
        output_dir = os.path.join(base_root, "output" + f"_{self.xircuits_filename}")

        params_path = os.path.join(output_dir, "model_params.npz").replace("\\", "/") if IS_WINDOWS \
            else os.path.join(output_dir, "model_params.npz")

        data_path = os.path.join(output_dir, "simulation_data.npz").replace("\\", "/") if IS_WINDOWS \
            else os.path.join(output_dir, "simulation_data.npz")
        return {
            "params_path": params_path,
            "data_path": data_path,
        }

    def edit_cell(self):
        return True

def _resolve_sbi_viewer_output_dir(component_inputs, xircuits_filename):
    """Resolve output artifact directory consistently with ``resolve_sbi_output_dir``."""
    inputs = component_inputs if isinstance(component_inputs, dict) else {}
    raw_out = strip_literal_quotes(inputs.get("output_dir"))
    if raw_out and raw_out != "None":
        return os.path.abspath(os.path.expanduser(raw_out))
    stem = normalize_xircuits_stem(xircuits_filename)
    if stem:
        return os.path.abspath(
            os.path.join(_tvb_utils.get_base_dir_web(), "output", f"output_{stem}")
        )
    return None


class _SbiArtifactNotebookGenerator(NotebookGenerator):
    """Shared helper base for lightweight matplotlib/numpy/tvb.inference SBI viewers."""

    def edit_cell(self):
        return True

    def _resolve_output_dir(self):
        return _resolve_sbi_viewer_output_dir(self.component_inputs, self.xircuits_filename)

    def _remote_hpc_note(self):
        stem = normalize_xircuits_stem(self.xircuits_filename) or "<xircuits_filename>"
        return (
            f"*In case of a remote run, download the `output_hpc_{stem}` folder from the job "
            "artifacts using `tvb-ext-unicore` and update the artifact path below.*"
        )


class SimulationBankSbiNotebookGenerator(_SbiArtifactNotebookGenerator):
    """Notebook viewer for ``OnlineSimulationBank`` prior-predictive simulation banks."""

    def get_notebook(self):
        self.add_markdown_cell("# Prior-Predictive Simulation Bank")
        self.add_markdown_cell(
            "#### Run the cell below to inspect bank diagnostics, prior parameter marginals, "
            "and summary feature distributions.\n\n" + self._remote_hpc_note()
        )
        self.add_code_cell(self.render_code())
        return self.notebook

    def render_code(self):
        out_dir = self._resolve_output_dir()
        bank_path = os.path.join(out_dir, "simulation_bank.npz") if out_dir else ""
        return (
            "import os\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "from tvb.datatypes.inference import SimulationBank\n\n"
            f"bank_path = {repr(bank_path)}\n"
            "if not bank_path or not os.path.exists(bank_path):\n"
            "    print(f'SimulationBank file not found: {bank_path}')\n"
            "else:\n"
            "    bank = SimulationBank.from_file(bank_path)\n"
            "    print('n_sims:', bank.n_sims)\n"
            "    print('n_valid:', bank.n_valid)\n"
            "    print('param_names:', list(bank.param_names or []))\n"
            "    print('feature_names:', list(bank.feature_names or []))\n\n"
            "    theta = np.asarray(bank.theta, dtype=np.float64) if bank.theta is not None else np.empty((0, 0))\n"
            "    if theta.ndim == 1 and theta.size > 0:\n"
            "        theta = theta.reshape(-1, 1)\n"
            "    feats = np.asarray(bank.features, dtype=np.float64) if bank.features is not None else np.empty((0, 0))\n"
            "    if feats.ndim == 1 and feats.size > 0:\n"
            "        feats = feats.reshape(-1, 1)\n\n"
            "    n_rows = theta.shape[0] if theta.ndim >= 2 else 0\n"
            "    if bank.valid_mask is not None and np.asarray(bank.valid_mask).size == n_rows and n_rows > 0:\n"
            "        valid_mask = np.asarray(bank.valid_mask, dtype=bool).ravel()\n"
            "    else:\n"
            "        valid_mask = np.ones(n_rows, dtype=bool)\n"
            "    n_sims_total = int(bank.n_sims) if (bank.n_sims is not None and int(bank.n_sims) > 0) else n_rows\n"
            "    n_val = int(bank.n_valid) if bank.n_valid is not None else int(np.sum(valid_mask))\n"
            "    n_inv = max(0, n_sims_total - n_val)\n\n"
            "    theta_valid = theta[valid_mask] if (n_rows > 0 and valid_mask.size == n_rows and np.any(valid_mask)) else theta\n"
            "    p_names = list(bank.param_names or [])\n"
            "    if theta_valid.ndim == 2 and theta_valid.shape[0] > 0 and theta_valid.shape[1] > 0:\n"
            "        dim = theta_valid.shape[1]\n"
            "        n_panels = dim + 1\n"
            "        if n_panels <= 6:\n"
            "            nrows, ncols = 1, n_panels\n"
            "        else:\n"
            "            ncols = 4\n"
            "            nrows = int(np.ceil(n_panels / ncols))\n"
            "        fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.2 * nrows), squeeze=False)\n"
            "        axes_flat = axes.ravel()\n"
            "        for d in range(dim):\n"
            "            ax = axes_flat[d]\n"
            "            col = theta_valid[:, d]\n"
            "            col = col[np.isfinite(col)]\n"
            "            if col.size > 0:\n"
            "                ax.hist(col, bins=min(25, max(5, col.size // 3)), color='C0', alpha=0.8, edgecolor='k', lw=0.4)\n"
            "            ax.set_title(p_names[d] if d < len(p_names) else f'theta_{d}')\n"
            "            ax.set_ylabel('Count')\n"
            "        ax_mask = axes_flat[dim]\n"
            "        ax_mask.bar(['Valid', 'Invalid'], [n_val, n_inv], color=['C2', 'C3'], alpha=0.85)\n"
            "        ax_mask.set_title('Simulation Validity')\n"
            "        for idx in range(n_panels, axes_flat.size):\n"
            "            axes_flat[idx].set_visible(False)\n"
            "        fig.tight_layout()\n"
            "    else:\n"
            "        print('No parameter samples available to plot.')\n\n"
            "    f_names = list(bank.feature_names or [])\n"
            "    feats_valid = (\n"
            "        feats[valid_mask]\n"
            "        if (feats.ndim >= 2 and feats.shape[0] == n_rows and valid_mask.size == n_rows and np.any(valid_mask))\n"
            "        else feats\n"
            "    )\n"
            "    if feats_valid.ndim == 2 and feats_valid.shape[0] > 0 and feats_valid.shape[1] > 0:\n"
            "        n_show = min(6, feats_valid.shape[1])\n"
            "        fig_f, axes_f = plt.subplots(1, n_show, figsize=(3.2 * n_show, 2.8), squeeze=False)\n"
            "        for j in range(n_show):\n"
            "            ax = axes_f[0, j]\n"
            "            col = feats_valid[:, j]\n"
            "            col = col[np.isfinite(col)]\n"
            "            if col.size > 0:\n"
            "                ax.hist(col, bins=min(25, max(5, col.size // 3)), color='C1', alpha=0.8, edgecolor='k', lw=0.4)\n"
            "            ax.set_title(f_names[j] if j < len(f_names) else f'feature_{j}')\n"
            "        fig_f.tight_layout()\n"
            "    elif feats_valid.ndim == 3 and feats_valid.shape[0] > 0 and feats_valid.shape[1] > 0 and feats_valid.shape[2] > 0:\n"
            "        print('token_features_shape:', tuple(feats_valid.shape))\n"
            "        n_show = min(6, feats_valid.shape[2])\n"
            "        fig_f, axes_f = plt.subplots(1, n_show, figsize=(3.2 * n_show, 2.8), squeeze=False)\n"
            "        for j in range(n_show):\n"
            "            ax = axes_f[0, j]\n"
            "            col = feats_valid[:, :, j].ravel()\n"
            "            col = col[np.isfinite(col)]\n"
            "            if col.size > 0:\n"
            "                ax.hist(col, bins=min(25, max(5, col.size // 3)), color='C1', alpha=0.8, edgecolor='k', lw=0.4)\n"
            "            ax.set_title(f'token_feat_{j}')\n"
            "            ax.set_ylabel('Count')\n"
            "        fig_f.tight_layout()\n"
            "    else:\n"
            "        print('No summary features available to plot.')\n"
            "    plt.show()\n"
        )


class CdeTrainingLossNotebookGenerator(_SbiArtifactNotebookGenerator):
    """Notebook viewer for ``TrainPosteriorCDE`` NLL training/validation curves."""

    def get_notebook(self):
        self.add_markdown_cell("# CDE Training Loss Curves")
        self.add_markdown_cell(
            "#### Run the cell below to inspect ``AmortizedPosterior`` metadata and "
            "training vs. validation NLL curves across ensemble members.\n\n" + self._remote_hpc_note()
        )
        self.add_code_cell(self.render_code())
        return self.notebook

    def render_code(self):
        out_dir = self._resolve_output_dir()
        post_path = os.path.join(out_dir, "amortized_posterior.npz") if out_dir else ""
        return (
            "import os\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "from tvb.datatypes.inference import AmortizedPosterior\n\n"
            "def _normalize_histories(meta_list, fallback_arr):\n"
            "    if isinstance(meta_list, (list, tuple)) and len(meta_list) > 0:\n"
            "        return [np.asarray(h, dtype=np.float64).ravel() for h in meta_list]\n"
            "    if fallback_arr is None:\n"
            "        return []\n"
            "    arr = np.asarray(fallback_arr, dtype=np.float64)\n"
            "    if arr.size == 0:\n"
            "        return []\n"
            "    if arr.ndim == 2:\n"
            "        return [arr[i].ravel() for i in range(arr.shape[0])]\n"
            "    return [arr.ravel()]\n\n"
            f"post_path = {repr(post_path)}\n"
            "if not post_path or not os.path.exists(post_path):\n"
            "    print(f'AmortizedPosterior file not found: {post_path}')\n"
            "else:\n"
            "    post = AmortizedPosterior.from_file(post_path)\n"
            "    print('estimator_kind:', post.estimator_kind)\n"
            "    print('ensemble_size:', post.ensemble_size)\n"
            "    print('backend_kind:', post.backend_kind)\n"
            "    print('param_names:', list(post.param_names or []))\n\n"
            "    meta = dict(post.training_metadata or {})\n"
            "    train_curves = _normalize_histories(meta.get('loss_histories'), post.loss_history)\n"
            "    val_curves = _normalize_histories(meta.get('val_loss_histories'), post.val_loss_history)\n"
            "    n_members = max(len(train_curves), len(val_curves))\n\n"
            "    if n_members == 0:\n"
            "        print('No training or validation NLL history recorded.')\n"
            "    else:\n"
            "        fig, axes = plt.subplots(1, n_members, figsize=(4.5 * n_members, 3.5), squeeze=False)\n"
            "        for idx in range(n_members):\n"
            "            ax = axes[0, idx]\n"
            "            tr = train_curves[idx] if idx < len(train_curves) else np.empty(0)\n"
            "            va = val_curves[idx] if idx < len(val_curves) else np.empty(0)\n"
            "            if tr.size > 0:\n"
            "                ax.plot(np.arange(1, tr.size + 1), tr, label='Train NLL', lw=1.6)\n"
            "            if va.size > 0:\n"
            "                if tr.size > 0 and va.size != tr.size:\n"
            "                    vx = np.linspace(1.0, float(tr.size), va.size)\n"
            "                else:\n"
            "                    vx = np.arange(1, va.size + 1)\n"
            "                ax.plot(vx, va, label='Val NLL', ls='--', lw=1.6)\n"
            "            ax.set_xlabel('Epoch')\n"
            "            ax.set_ylabel('NLL')\n"
            "            ax.set_title(f'Member {idx} ({post.estimator_kind})')\n"
            "            if tr.size > 0 or va.size > 0:\n"
            "                ax.legend(loc='best')\n"
            "        fig.tight_layout()\n"
            "        plt.show()\n"
        )


class CalibrationReportNotebookGenerator(_SbiArtifactNotebookGenerator):
    """Notebook viewer for ``CalibratePosterior`` SBC and coverage diagnostics."""

    def get_notebook(self):
        self.add_markdown_cell("# Posterior Calibration Report (SBC & Coverage)")
        self.add_markdown_cell(
            "#### Run the cell below to plot empirical vs. nominal coverage, shrinkage vs. |z-score|, "
            "and Simulation-Based Calibration (SBC) rank histograms.\n\n" + self._remote_hpc_note()
        )
        self.add_code_cell(self.render_code())
        return self.notebook

    def render_code(self):
        out_dir = self._resolve_output_dir()
        report_path = os.path.join(out_dir, "calibration_report.npz") if out_dir else ""
        return (
            "import os\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "from tvb.datatypes.inference import PosteriorCalibrationReport\n"
            "from tvb.inference import calibration_plot, sbc_histogram\n\n"
            f"report_path = {repr(report_path)}\n"
            "if not report_path or not os.path.exists(report_path):\n"
            "    print(f'PosteriorCalibrationReport file not found: {report_path}')\n"
            "else:\n"
            "    report = PosteriorCalibrationReport.from_file(report_path)\n"
            "    print('param_names:', list(report.param_names or []))\n"
            "    print('n_calibration:', report.n_calibration, 'n_posterior_samples:', report.n_posterior_samples)\n"
            "    if report.ks_pvalues is not None and np.asarray(report.ks_pvalues).size > 0:\n"
            "        print('ks_pvalues:', np.asarray(report.ks_pvalues))\n"
            "    if report.coverage_levels is not None and np.asarray(report.coverage_levels).size > 0:\n"
            "        print('coverage_levels:', np.asarray(report.coverage_levels))\n"
            "        if report.central_coverage is not None:\n"
            "            print('central_coverage:', np.asarray(report.central_coverage))\n"
            "        if report.hpd_coverage is not None:\n"
            "            print('hpd_coverage:', np.asarray(report.hpd_coverage))\n"
            "    if report.shrinkage is not None and np.asarray(report.shrinkage).size > 0:\n"
            "        print('mean_shrinkage:', np.nanmean(np.asarray(report.shrinkage), axis=0))\n"
            "    if report.zscore is not None and np.asarray(report.zscore).size > 0:\n"
            "        print('mean_abs_zscore:', np.nanmean(np.abs(np.asarray(report.zscore)), axis=0))\n\n"
            "    ranks = np.asarray(report.sbc_ranks) if getattr(report, 'sbc_ranks', None) is not None else np.empty((0,))\n"
            "    if ranks.size > 0:\n"
            "        calibration_plot(report)\n"
            "        n_post = int(report.n_posterior_samples or 0)\n"
            "        if n_post > 0:\n"
            "            n_cal = int(report.n_calibration or 0)\n"
            "            nb = min(20, max(5, n_cal // 10 if n_cal > 0 else 10))\n"
            "            nb = min(nb, max(1, n_post))\n"
            "            sbc_histogram(\n"
            "                ranks,\n"
            "                n_posterior_samples=n_post,\n"
            "                n_bins=nb,\n"
            "                plot=True,\n"
            "                param_names=list(report.param_names or []) or None,\n"
            "            )\n"
            "    else:\n"
            "        print('No SBC ranks available for calibration plots.')\n"
            "    plt.show()\n"
        )


class PosteriorResultNotebookGenerator(_SbiArtifactNotebookGenerator):
    """Notebook viewer for ``InferPosterior`` pairplots and active subspace analysis."""

    def get_notebook(self):
        self.add_markdown_cell("# Posterior Pairplot & Active Subspace")
        self.add_markdown_cell(
            "#### Run the cell below to visualize 1D/2D posterior marginals (with optional ``true_theta``) "
            "and active subspace eigenspectrum diagnostics.\n\n" + self._remote_hpc_note()
        )
        self.add_code_cell(self.render_code())
        return self.notebook

    def render_code(self):
        out_dir = self._resolve_output_dir()
        result_path = os.path.join(out_dir, "posterior_result.npz") if out_dir else ""
        true_theta_path = os.path.join(out_dir, "true_theta.npy") if out_dir else ""
        return (
            "import os\n"
            "import matplotlib.pyplot as plt\n"
            "import numpy as np\n"
            "from tvb.datatypes.inference import PosteriorResult\n"
            "from tvb.inference import pairplot\n\n"
            f"result_path = {repr(result_path)}\n"
            f"true_theta_path = {repr(true_theta_path)}\n"
            "if not result_path or not os.path.exists(result_path):\n"
            "    print(f'PosteriorResult file not found: {result_path}')\n"
            "else:\n"
            "    result = PosteriorResult.from_file(result_path)\n"
            "    true_theta = np.load(true_theta_path, allow_pickle=False) if (true_theta_path and os.path.exists(true_theta_path)) else None\n"
            "    p_names = list(result.param_names or [])\n"
            "    print('param_names:', p_names)\n"
            "    print('posterior_mean:', result.posterior_mean)\n"
            "    print('posterior_std:', result.posterior_std)\n"
            "    print('map_estimate:', result.map_estimate)\n\n"
            "    samples = np.asarray(result.samples, dtype=np.float64) if result.samples is not None else np.empty((0, 0))\n"
            "    if samples.ndim == 1 and samples.size > 0:\n"
            "        samples = samples.reshape(-1, 1)\n"
            "    if samples.ndim == 2 and samples.shape[0] > 0:\n"
            "        samples = samples[np.all(np.isfinite(samples), axis=1)]\n"
            "    if samples.ndim == 2 and samples.shape[0] > 0 and samples.shape[1] > 0:\n"
            "        pairplot(samples, true_theta=true_theta, param_names=p_names or None)\n"
            "    else:\n"
            "        print('No finite posterior samples available for pairplot.')\n\n"
            "    eigvals = (\n"
            "        np.asarray(result.active_eigenvalues, dtype=np.float64).ravel()\n"
            "        if result.active_eigenvalues is not None\n"
            "        else np.empty(0, dtype=np.float64)\n"
            "    )\n"
            "    if eigvals.size > 0 and np.all(np.isfinite(eigvals)):\n"
            "        eigvecs = (\n"
            "            np.asarray(result.active_eigenvectors, dtype=np.float64)\n"
            "            if result.active_eigenvectors is not None\n"
            "            else np.empty((0, 0), dtype=np.float64)\n"
            "        )\n"
            "        n_panels = 2 if eigvecs.ndim == 2 and eigvecs.size > 0 else 1\n"
            "        fig_as, axes_as = plt.subplots(1, n_panels, figsize=(4.5 * n_panels, 3.6), squeeze=False)\n"
            "        ax_scree = axes_as[0, 0]\n"
            "        xpos = np.arange(eigvals.size)\n"
            "        ax_scree.bar(xpos, eigvals, color='C0', alpha=0.85, edgecolor='k', lw=0.4)\n"
            "        ax_scree.set_xticks(xpos)\n"
            "        ax_scree.set_xticklabels([f'AS{k}' for k in xpos])\n"
            "        ax_scree.set_ylabel('Eigenvalue')\n"
            "        ax_scree.set_title('Active Subspace Scree')\n"
            "        if n_panels == 2:\n"
            "            ax_vec = axes_as[0, 1]\n"
            "            im = ax_vec.imshow(eigvecs, aspect='auto', cmap='RdBu_r')\n"
            "            fig_as.colorbar(im, ax=ax_vec)\n"
            "            ax_vec.set_xlabel('Active mode')\n"
            "            if p_names and len(p_names) == eigvecs.shape[0]:\n"
            "                ax_vec.set_yticks(np.arange(len(p_names)))\n"
            "                ax_vec.set_yticklabels(p_names)\n"
            "            ax_vec.set_title('Active Eigenvectors')\n"
            "        fig_as.tight_layout()\n"
            "    plt.show()\n"
        )


def _clean_component_path(component_path):
    """Normalize a relative or absolute component file path into a dotted Python module path."""
    if not isinstance(component_path, str):
        return None
    norm = component_path.strip().replace("\\", "/")
    if not norm or not norm.endswith(".py"):
        return None
    if ".." in norm.split("/"):
        return None
    norm = norm[:-3]
    marker = "xai_components/"
    idx = norm.rfind(marker)
    if idx != -1:
        norm = norm[idx:]
    norm = norm.lstrip("./").strip("/")
    if not norm:
        return None
    module_name = norm.replace("/", ".").strip(".")
    if (
        not module_name
        or not module_name.startswith("xai_components.")
        or any(not part.isidentifier() for part in module_name.split("."))
    ):
        return None
    return module_name


def determine_component_class(component_name, component_path):
    if not component_name:
        return None
    module_name = _clean_component_path(component_path)
    if module_name is None:
        LOGGER.error(f"Invalid component path provided for {component_name}: {component_path!r}")
        return None
    try:
        component_module = importlib.import_module(module_name)
        return getattr(component_module, component_name)
    except (ModuleNotFoundError, ImportError) as e:
        LOGGER.error(f"Module not found while loading {component_path}: {e}")
    except (AttributeError, ValueError, TypeError):
        LOGGER.error(f"Class {component_name} not found in module {component_path}.")

    return None

