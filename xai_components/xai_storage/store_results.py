# -*- coding: utf-8 -*-
#
# "TheVirtualBrain - Widgets" package
#
# (c) 2022-2026, TVB Widgets Team
#

import json
import os
import shutil
import uuid
from datetime import datetime
from typing import Literal

import ebrains_storage
import numpy
import scipy.sparse as sp
from ebrains_storage.exceptions import DoesNotExist
from tvb_ext_bucket.ebrains_drive_wrapper import BucketWrapper
from tvb_ext_bucket.exceptions import CollabAccessError

from tvbextxircuits.utils import *
from xai_components.base import InArg, InCompArg, xai_component
from xai_components.base_tvb import ComponentWithWidget, TVBComponent
from xai_components.logger.builder import get_logger

LOGGER = get_logger(__name__)


def _iter_data_pieces(value):
    """Yield individual datatypes from single items, flat lists, or nested lists without mutating inputs."""
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_data_pieces(item)
    elif value is not None:
        yield value


def _unique_file_path(output_directory, filename):
    """Return a non-colliding path in ``output_directory`` by appending ``_1``, ``_2``, ... when needed."""
    os.makedirs(output_directory, exist_ok=True)
    candidate = os.path.join(output_directory, filename)
    if not os.path.exists(candidate):
        return candidate
    stem, ext = os.path.splitext(filename)
    idx = 1
    while True:
        candidate = os.path.join(output_directory, f"{stem}_{idx}{ext}")
        if not os.path.exists(candidate):
            return candidate
        idx += 1


def _try_populate_datatypes_registry():
    """Populate TVB's neocom datatype registry when ``tvb_framework`` is importable."""
    try:
        from tvb.config.init.datatypes_registry import populate_datatypes_registry

        populate_datatypes_registry()
        return True
    except ImportError:
        return False


def _gid_hex(obj):
    gid = getattr(obj, "gid", None)
    if gid is not None:
        if hasattr(gid, "hex"):
            return gid.hex
        text = str(gid).replace("-", "").strip()
        if text:
            return text
    return uuid.uuid4().hex


def _build_h5_filename(data_piece):
    cls_name = type(data_piece).__name__
    gid_hex = _gid_hex(data_piece)
    try:
        from tvb.storage.storage_interface import StorageInterface

        return StorageInterface.FILE_NAME_STRUCTURE.format(cls_name, gid_hex)
    except ImportError:
        return f"{cls_name}_{gid_hex}.h5"


def _csr_arrays(mtx):
    csr = mtx if isinstance(mtx, sp.csr_matrix) else sp.csr_matrix(mtx)
    return (
        numpy.asarray(csr.data),
        numpy.asarray(csr.indices),
        numpy.asarray(csr.indptr),
        numpy.asarray(csr.shape, dtype=numpy.int64),
    )


def _resolve_hpc_launch(ctx):
    args = ctx.get('args') if isinstance(ctx, dict) else None
    return bool(getattr(args, 'is_hpc_launch', False)) if args is not None else False


def _store_batch_files(data_value, temp_local_directory, save_format):
    if data_value is None:
        raise ValueError("data_to_store cannot be None.")
    fmt = "npz" if save_format is None else str(save_format)
    files_to_upload = []
    for data_piece in _iter_data_pieces(data_value):
        data_file = StoreFactory.store_data_piece(data_piece, temp_local_directory, fmt)
        files_to_upload.append(data_file)
    return files_to_upload


@xai_component(color='rgb(153,0,102)')
class StoreResultsToDrive(ComponentWithWidget):
    """Store TVB simulation or inference datatypes to EBRAINS Drive in H5 or NPZ format."""

    data_to_store: InCompArg[any]
    collab_name: InCompArg[str]
    folder_path: InArg[str]
    format: InArg[Literal['h5', 'npz']]

    def __init__(self):
        super(TVBComponent, self).__init__()
        self.done = False
        self.next = None
        self.is_hpc_launch = False
        self.data_to_store.value = []
        self.collab_name.value = ''
        self.folder_path.value = ''
        self.format.value = 'npz'

    def execute(self, ctx) -> None:
        self.is_hpc_launch = _resolve_hpc_launch(ctx)
        folder_path = self.folder_path.value or ''
        if self.is_hpc_launch:
            # Save the config in json format for stage-out step
            json_config = {COLLAB_NAME_KEY: self.collab_name.value,
                           FOLDER_PATH_KEY: folder_path}
            with open(STORAGE_CONFIG_FILE, 'w') as f:
                json.dump(json_config, f)
        self._store_to_drive()

    def _store_to_drive(self):
        # prepare output folder
        temp_local_directory = create_temporary_dir()
        try:
            files_to_upload = _store_batch_files(
                self.data_to_store.value, temp_local_directory, self.format.value
            )
        except Exception:
            if os.path.isdir(temp_local_directory):
                remove_temporary_dir(temp_local_directory)
            raise

        if not files_to_upload:
            LOGGER.warning("No non-empty data pieces to store; skipping Drive upload.")
            remove_temporary_dir(temp_local_directory)
            return

        if not self.is_hpc_launch:
            is_stored = self._upload_to_drive(files_to_upload, temp_local_directory)
            if is_stored:
                remove_temporary_dir(temp_local_directory)

    @staticmethod
    def connect_to_drive():
        from tvbwidgets.core.auth import get_current_token

        bearer_token = get_current_token()
        client = ebrains_storage.connect(token=bearer_token)
        return client

    @staticmethod
    def create_results_folder_in_collab(collab_name, folder_path, output_directory):
        drive_client = StoreResultsToDrive.connect_to_drive()
        repos = drive_client.repos.get_repos_by_name(collab_name)

        if repos is None or len(repos) == 0:
            LOGGER.error(f'Could not find the selected Collab {collab_name} within the Drive.')
            return False

        if len(repos) > 1:
            LOGGER.warn(f'Found multiple Collabs with the name {collab_name}. Storing files to the first one...')

        folder_path = folder_path or ''
        if not folder_path.startswith('/'):
            folder_path = '/' + folder_path

        try:
            folder = repos[0].get_dir(folder_path)
        except DoesNotExist:
            folder = repos[0].get_dir('/')
            LOGGER.warn(f'Folder {folder_path} does not exist under the chosen Collab. Will store files under root...')

        sub_folder = folder.mkdir(output_directory)
        LOGGER.info(f'Folder {sub_folder.path} has been created into Drive, under Collab {collab_name}')
        return sub_folder

    def _upload_to_drive(self, files_to_upload, output_directory):
        LOGGER.info('Uploading files to Drive...')
        sub_folder = self.create_results_folder_in_collab(
            self.collab_name.value, self.folder_path.value or '', output_directory
        )
        if sub_folder is False:
            return False

        for file_to_upload in files_to_upload:
            file = sub_folder.upload_local_file(file_to_upload)
            LOGGER.info(f'File {file.path} has been stored to Drive')
        return True


@xai_component(color='rgb(153,0,102)')
class StoreResultsToBucket(ComponentWithWidget):
    """Store TVB simulation or inference datatypes to an EBRAINS Data Bucket in H5 or NPZ format."""

    data_to_store: InCompArg[any]
    bucket_name: InCompArg[str]
    folder_path: InArg[str]
    format: InArg[Literal['h5', 'npz']]

    def __init__(self):
        super(TVBComponent, self).__init__()
        self.done = False
        self.next = None
        self.is_hpc_launch = False
        self.data_to_store.value = []
        self.bucket_name.value = ''
        self.folder_path.value = ''
        self.format.value = 'npz'

    def execute(self, ctx) -> None:
        self.is_hpc_launch = _resolve_hpc_launch(ctx)
        folder_path = self.folder_path.value or ''
        if self.is_hpc_launch:
            # Save the config in json format for stage-out step
            json_config = {BUCKET_NAME_KEY: self.bucket_name.value,
                           FOLDER_PATH_KEY: folder_path}
            with open(STORAGE_CONFIG_FILE, 'w') as f:
                json.dump(json_config, f)
        self._store_to_bucket()

    def _upload_to_bucket(self, files_to_upload, output_directory):
        LOGGER.info('Uploading files to Bucket...')
        bucket_wrapper = BucketWrapper()
        folder_prefix = self.folder_path.value or ''

        for file_to_upload in files_to_upload:
            filename = os.path.basename(file_to_upload)
            folder = os.path.join(folder_prefix, output_directory)

            try:
                is_uploaded = bucket_wrapper.upload_file_to(file_to_upload, self.bucket_name.value, folder, filename)
                if is_uploaded:
                    LOGGER.info(f'File {file_to_upload} has been stored to Bucket')
                else:
                    LOGGER.info(f'Could not upload file {file_to_upload} to the selected Bucket. '
                                f'You can find the results locally.')
                    return False

            except CollabAccessError:
                LOGGER.info(f'Could not upload file {file_to_upload} to the selected Bucket. '
                            f'You can find the results locally.')
                return False
        return True

    def _store_to_bucket(self):
        # prepare output folder
        temp_local_directory = create_temporary_dir()
        try:
            files_to_upload = _store_batch_files(
                self.data_to_store.value, temp_local_directory, self.format.value
            )
        except Exception:
            if os.path.isdir(temp_local_directory):
                remove_temporary_dir(temp_local_directory)
            raise

        if not files_to_upload:
            LOGGER.warning("No non-empty data pieces to store; skipping Bucket upload.")
            remove_temporary_dir(temp_local_directory)
            return

        if not self.is_hpc_launch:
            is_stored = self._upload_to_bucket(files_to_upload, temp_local_directory)
            if is_stored:
                remove_temporary_dir(temp_local_directory)


def create_temporary_dir():
    base = STORE_RESULTS_DIR + f"_{datetime.now().strftime(DIR_TIME_STAMP_FRMT)}"
    dirname = base
    idx = 1
    while os.path.exists(dirname):
        dirname = f"{base}_{idx}"
        idx += 1
    os.makedirs(dirname)
    return dirname


def remove_temporary_dir(dirname):
    LOGGER.info(f'Removing temporary local folder {dirname}')
    shutil.rmtree(dirname)


class StoreFactory(object):

    @staticmethod
    def store_data_piece(data_piece, output_directory, save_format):
        from tvb.datatypes.time_series import TimeSeries

        if isinstance(data_piece, TimeSeries):
            return StoreFactory.store_time_series(data_piece, output_directory, save_format)

        try:
            from tvb.datatypes.inference import (
                AmortizedPosterior,
                PosteriorCalibrationReport,
                PosteriorResult,
                SimulationBank,
            )
        except ImportError:
            inference_types = ()
        else:
            inference_types = (
                SimulationBank,
                AmortizedPosterior,
                PosteriorCalibrationReport,
                PosteriorResult,
            )

        if inference_types and isinstance(data_piece, inference_types):
            return StoreFactory.store_inference_datatype(data_piece, output_directory, save_format)

        try:
            from tvb.simulator.mosaic import NetworkSet
        except ImportError:
            NetworkSet = None

        if NetworkSet is not None and isinstance(data_piece, NetworkSet):
            return StoreFactory.store_network_set(data_piece, output_directory, save_format)

        msg = (
            f"Cannot store data of type {type(data_piece)} yet. "
            f"Supported types: TimeSeries, NetworkSet, SimulationBank, AmortizedPosterior, "
            f"PosteriorCalibrationReport, PosteriorResult."
        )
        LOGGER.error(msg)
        raise ValueError(msg)

    @staticmethod
    def store_time_series(time_series, output_directory, save_format):
        if save_format == 'h5':
            from tvb.core.neocom import h5

            ts_file_name = _build_h5_filename(time_series)
            ts_file_path = _unique_file_path(output_directory, ts_file_name)
            LOGGER.info(f"Storing timeseries for {time_series.title} monitor temporary to {ts_file_path}...")
            _try_populate_datatypes_registry()
            h5.store(time_series, ts_file_path)
        elif save_format == 'npz':
            raw_title = getattr(time_series, 'title', None)
            raw_str = str(raw_title).strip() if raw_title is not None else ''
            safe_title = raw_str.replace(os.sep, '_').replace('/', '_').replace('\\', '_').replace('\0', '_').strip()
            if not safe_title:
                safe_title = type(time_series).__name__
            ts_file_path = _unique_file_path(output_directory, f"timeseries_{safe_title}.npz")
            LOGGER.info(f"Storing timeseries for {safe_title} monitor temporary to {ts_file_path}...")
            numpy.savez(ts_file_path, data=time_series.data, time=time_series.time)
        else:
            raise NotImplementedError("this format is not supported yet")
        return ts_file_path

    @staticmethod
    def store_inference_datatype(data_piece, output_directory, save_format):
        if save_format not in ('h5', 'npz'):
            raise NotImplementedError("this format is not supported yet")

        if save_format == 'h5':
            _try_populate_datatypes_registry()
            file_name = _build_h5_filename(data_piece)
        else:
            file_name = f"{type(data_piece).__name__}_{_gid_hex(data_piece)}.npz"

        file_path = _unique_file_path(output_directory, file_name)
        LOGGER.info(f"Storing {type(data_piece).__name__} to {file_path}...")
        data_piece.save(file_path)
        return file_path

    @staticmethod
    def store_network_set(network_set, output_directory, save_format):
        if save_format not in ('h5', 'npz'):
            raise NotImplementedError("this format is not supported yet")

        if save_format == 'h5':
            file_path = _unique_file_path(output_directory, _build_h5_filename(network_set))
            LOGGER.info(f"Storing NetworkSet to {file_path}...")
            if _try_populate_datatypes_registry():
                try:
                    from tvb.core.neocom import h5 as neocom_h5

                    h5_cls = neocom_h5.REGISTRY.get_h5file_for_datatype(type(network_set))
                    if h5_cls is not None and h5_cls is not neocom_h5.H5File:
                        neocom_h5.store(network_set, file_path)
                        return file_path
                except ImportError:
                    pass

            import h5py

            with h5py.File(file_path, 'w') as h5f:
                h5f.attrs['_cls_name'] = 'NetworkSet'
                h5f.attrs['gid'] = str(getattr(network_set, 'gid', '') or '')

                subnets_grp = h5f.create_group('subnets')
                for idx, sn in enumerate(getattr(network_set, 'subnets', None) or ()):
                    sg = subnets_grp.create_group(f'sn_{idx}')
                    sg.attrs['name'] = str(getattr(sn, 'name', f'subnet_{idx}'))
                    sg.attrs['nnodes'] = int(getattr(sn, 'nnodes', 0) or 0)
                    sg.attrs['model'] = (
                        type(sn.model).__name__ if getattr(sn, 'model', None) is not None else ''
                    )
                    sg.attrs['scheme'] = (
                        type(sn.scheme).__name__ if getattr(sn, 'scheme', None) is not None else ''
                    )
                    if getattr(sn, 'node_indices', None) is not None:
                        sg.create_dataset('node_indices', data=numpy.asarray(sn.node_indices, dtype=numpy.int64))
                    intra_grp = sg.create_group('intra_projections')
                    for p_idx, proj in enumerate(getattr(sn, 'projections', None) or ()):
                        pg = intra_grp.create_group(f'p_{p_idx}')
                        StoreFactory._write_projection_h5_group(pg, proj)

                projs_grp = h5f.create_group('projections')
                for p_idx, proj in enumerate(getattr(network_set, 'projections', None) or ()):
                    pg = projs_grp.create_group(f'p_{p_idx}')
                    src_obj = getattr(proj, 'source', None)
                    tgt_obj = getattr(proj, 'target', None)
                    pg.attrs['source_name'] = str(getattr(src_obj, 'name', None) or '')
                    pg.attrs['target_name'] = str(getattr(tgt_obj, 'name', None) or '')
                    StoreFactory._write_projection_h5_group(pg, proj)

            return file_path

        # save_format == 'npz'
        file_path = _unique_file_path(output_directory, f"NetworkSet_{_gid_hex(network_set)}.npz")
        LOGGER.info(f"Storing NetworkSet summary and projections to {file_path}...")
        payload = {}
        subnet_meta = []
        for idx, sn in enumerate(getattr(network_set, 'subnets', None) or ()):
            has_idx = getattr(sn, 'node_indices', None) is not None
            if has_idx:
                payload[f'subnet_{idx}_node_indices'] = numpy.asarray(sn.node_indices, dtype=numpy.int64)
            intra_meta = []
            for p_idx, proj in enumerate(getattr(sn, 'projections', None) or ()):
                prefix = f'subnet_{idx}_intra_{p_idx}'
                intra_meta.append(StoreFactory._collect_projection_npz(payload, prefix, proj))
            subnet_meta.append(
                {
                    'name': str(getattr(sn, 'name', f'subnet_{idx}')),
                    'nnodes': int(getattr(sn, 'nnodes', 0) or 0),
                    'model': type(sn.model).__name__ if getattr(sn, 'model', None) is not None else '',
                    'scheme': type(sn.scheme).__name__ if getattr(sn, 'scheme', None) is not None else '',
                    'has_node_indices': bool(has_idx),
                    'intra_projections': intra_meta,
                }
            )

        proj_meta = []
        for p_idx, proj in enumerate(getattr(network_set, 'projections', None) or ()):
            prefix = f'proj_{p_idx}'
            entry = StoreFactory._collect_projection_npz(payload, prefix, proj)
            src_obj = getattr(proj, 'source', None)
            tgt_obj = getattr(proj, 'target', None)
            entry['source_name'] = str(getattr(src_obj, 'name', None) or '')
            entry['target_name'] = str(getattr(tgt_obj, 'name', None) or '')
            proj_meta.append(entry)

        meta = {
            'gid': str(getattr(network_set, 'gid', '') or ''),
            'subnets': subnet_meta,
            'projections': proj_meta,
        }
        payload['_metadata_json'] = numpy.array(json.dumps(meta))
        numpy.savez(file_path, **payload)
        return file_path

    @staticmethod
    def _write_projection_h5_group(pg, proj):
        raw_scale = getattr(proj, 'scale', None)
        pg.attrs['scale'] = 1.0 if raw_scale is None else float(raw_scale)
        if getattr(proj, 'source_cvar', None) is not None:
            pg.create_dataset('source_cvar', data=numpy.asarray(proj.source_cvar, dtype=numpy.int64))
        if getattr(proj, 'target_cvar', None) is not None:
            pg.create_dataset('target_cvar', data=numpy.asarray(proj.target_cvar, dtype=numpy.int64))
        if getattr(proj, 'mode_map', None) is not None:
            pg.create_dataset('mode_map', data=numpy.asarray(proj.mode_map))
        if getattr(proj, 'weights', None) is not None:
            w_grp = pg.create_group('weights')
            data, indices, indptr, shape = _csr_arrays(proj.weights)
            w_grp.create_dataset('data', data=data)
            w_grp.create_dataset('indices', data=indices)
            w_grp.create_dataset('indptr', data=indptr)
            w_grp.create_dataset('shape', data=shape)
        if getattr(proj, 'lengths', None) is not None:
            l_grp = pg.create_group('lengths')
            data, indices, indptr, shape = _csr_arrays(proj.lengths)
            l_grp.create_dataset('data', data=data)
            l_grp.create_dataset('indices', data=indices)
            l_grp.create_dataset('indptr', data=indptr)
            l_grp.create_dataset('shape', data=shape)

    @staticmethod
    def _collect_projection_npz(payload, prefix, proj):
        has_weights = getattr(proj, 'weights', None) is not None
        has_lengths = getattr(proj, 'lengths', None) is not None
        has_mode_map = getattr(proj, 'mode_map', None) is not None
        if has_weights:
            data, indices, indptr, shape = _csr_arrays(proj.weights)
            payload[f'{prefix}_weights_data'] = data
            payload[f'{prefix}_weights_indices'] = indices
            payload[f'{prefix}_weights_indptr'] = indptr
            payload[f'{prefix}_weights_shape'] = shape
        if has_lengths:
            data, indices, indptr, shape = _csr_arrays(proj.lengths)
            payload[f'{prefix}_lengths_data'] = data
            payload[f'{prefix}_lengths_indices'] = indices
            payload[f'{prefix}_lengths_indptr'] = indptr
            payload[f'{prefix}_lengths_shape'] = shape
        if has_mode_map:
            payload[f'{prefix}_mode_map'] = numpy.asarray(proj.mode_map)
        raw_scale = getattr(proj, 'scale', None)
        return {
            'scale': 1.0 if raw_scale is None else float(raw_scale),
            'source_cvar': (
                numpy.asarray(proj.source_cvar, dtype=numpy.int64).ravel().tolist()
                if getattr(proj, 'source_cvar', None) is not None
                else None
            ),
            'target_cvar': (
                numpy.asarray(proj.target_cvar, dtype=numpy.int64).ravel().tolist()
                if getattr(proj, 'target_cvar', None) is not None
                else None
            ),
            'has_weights': bool(has_weights),
            'has_lengths': bool(has_lengths),
            'has_mode_map': bool(has_mode_map),
        }
