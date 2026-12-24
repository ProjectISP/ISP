import gc
import pickle
from PyQt5.QtCore import pyqtSlot
from scipy.signal import find_peaks
from isp.DataProcessing import SeismogramDataAdvanced, ConvolveWaveletScipy
from isp.Gui import pw, pqg
import matplotlib.pyplot as plt
from isp.Gui.Frames import MatplotlibCanvas, MessageDialog
from isp.Gui.Frames.parameters import ParametersSettings
from isp.Gui.Frames.stations_info import StationsInfo
from isp.Gui.Frames.uis_frames import UiFrequencyTime
from isp.Gui.Utils.pyqt_utils import add_save_load, BindPyqtObject
from sys import platform
from isp.Utils import ObspyUtil
from isp.seismogramInspector.MTspectrogram import hilbert_gauss
from isp.ant.signal_processing_tools import noise_processing
from isp.ant import dispersion_core as dcore
import numpy as np
from obspy import read
import os
from isp.Gui.Utils import CollectionLassoSelector
# from isp.Gui.Frames.project_frame_dispersion import Project


@add_save_load()
class FrequencyTimeFrame(pw.QWidget, UiFrequencyTime):
    def __init__(self, project):
        super(FrequencyTimeFrame, self).__init__()

        self.setupUi(self)
        self.project = project

        self.solutions = []
        self.periods_now = []
        # one colour per ridge (cycled if more ridges are asked for)
        self.colors = ["white", "green", "black", "orange", "cyan", "yellow", "red", "blue"]
        self._stations_info = {}
        self.parameters = ParametersSettings()

        # Binds
        self.root_path_bind = BindPyqtObject(self.rootPathForm_2, self.onChange_root_path)
        self.canvas_plot1 = MatplotlibCanvas(self.widget_plot_up, ncols=1, constrained_layout=False)
        top = 0.900
        bottom = 0.180
        left = 0.045
        right = 0.720
        wspace = 0.135
        self.canvas_plot1.figure.subplots_adjust(left=left, bottom=bottom, right=right, top=top,
                                                 wspace=wspace, hspace=0.0)

        ax = self.canvas_plot1.get_axe(0)
        left, width = 0.2, 0.55
        bottom, height = 0.180, 0.72
        spacing = 0.02
        coords_ax = [left+width+spacing, bottom, 0.2, height]
        self.fig = ax.get_figure()
        #self.ax_seism1 = self.fig.add_axes(coords_ax, sharey = ax)
        self.ax_seism1 = self.fig.add_axes(coords_ax)
        self.ax_seism1.yaxis.tick_right()

        # Add file selector to the widget
        #self.file_selector = FilesView(self.root_path_bind.value, parent=self.fileSelectorWidget_2,
        #                               on_change_file_callback=lambda file_path: self.onChange_file(file_path))

        # Binds
        self.selectDirBtn_2.clicked.connect(lambda: self.on_click_select_directory(self.root_path_bind))

        # action
        self.plotBtn.clicked.connect(self.plot_seismogram)
        self.plot2Btn.clicked.connect(self.run_phase_vel)
        self.stationsBtn.clicked.connect(self.stations_info)
        self.macroBtn.clicked.connect(lambda: self.open_parameters_settings())
        self.saveBtn.clicked.connect(self.save_to_project)
        self.removeBtn.clicked.connect(self.remove_from_project)
        self.refreshTableBtn.clicked.connect(self.refresh_table)
        self.dispersionProjectBtn.clicked.connect(self.open_disp_proj)

        # shortcuts
        self.selectors_phase_vel = []
        self.selectors_group_vel = []
        self.whiten_egf = False          # Ctrl+W: recompute the group velocity on the whitened EGF
        self.phase_view_model = False    # Ctrl+M: phase branches unwrapped and labelled by the model
        self.shortcut_whiten = pw.QShortcut(pqg.QKeySequence('Ctrl+W'), self)
        self.shortcut_whiten.activated.connect(self.toggle_whitening)
        self.shortcut_phase_view = pw.QShortcut(pqg.QKeySequence('Ctrl+M'), self)
        self.shortcut_phase_view.activated.connect(self.toggle_phase_view)
        # Ridge sets shown in the group-velocity map, three modes (Ctrl+R cycles):
        #   "dots"      maximum along velocity per period (flat parts)
        #   "triangles" maximum along period per velocity (steep parts, water layers)
        #   "both"      both sets; one lasso selects from both and the pick is merged
        #               (triangles where the curve is steep, dots where it is flat, one
        #               point per period bin, isolated points dropped)
        # Widget ridgesAlongPeriodCB (optional): QComboBox with the 3 items in this order,
        # or a QCheckBox (made tri-state: unchecked dots, checked triangles, partial both).
        self.ridge_mode = "dots"
        self.shortcut_vel_ridges = pw.QShortcut(pqg.QKeySequence('Ctrl+R'), self)
        self.shortcut_vel_ridges.activated.connect(self.toggle_vel_ridges)
        cb = getattr(self, "ridgesAlongPeriodCB", None)
        if cb is not None:
            if hasattr(cb, "setTristate"):
                cb.setTristate(True)
                cb.stateChanged.connect(self._ridge_mode_changed)
            elif hasattr(cb, "currentIndexChanged"):
                cb.currentIndexChanged.connect(self._ridge_mode_changed)
        self.pm_on = False               # Ctrl+F: phase-matched filter from the group pick
        self.pm_T = self.pm_U = None
        self.shortcut_phase_match = pw.QShortcut(pqg.QKeySequence('Ctrl+F'), self)
        self.shortcut_phase_match.activated.connect(self.toggle_phase_match)
        # "custom" reference model: path-specific curves (make_path_models.py) from a folder
        self._setup_custom_model()
        # Ctrl+B: select the whole phase branch under the mouse (Ctrl+Shift+B: add it)
        self.shortcut_branch = pw.QShortcut(pqg.QKeySequence('Ctrl+B'), self)
        self.shortcut_branch.activated.connect(lambda: self.select_branch_at_mouse(add=False))
        self.shortcut_branch_add = pw.QShortcut(pqg.QKeySequence('Ctrl+Shift+B'), self)
        self.shortcut_branch_add.activated.connect(lambda: self.select_branch_at_mouse(add=True))

    _RIDGE_MODES = ("dots", "triangles", "both")

    def _get_ridge_mode(self):
        cb = getattr(self, "ridgesAlongPeriodCB", None)
        if cb is not None and hasattr(cb, "checkState"):
            st = cb.checkState()
            st = int(getattr(st, "value", st))
            return {0: "dots", 1: "both", 2: "triangles"}.get(st, "dots")
        if cb is not None and hasattr(cb, "currentIndex"):
            i = int(cb.currentIndex())
            return self._RIDGE_MODES[i] if 0 <= i < 3 else "dots"
        mode = getattr(self, "ridge_mode", None)
        if mode is None:                 # older attribute
            mode = "triangles" if getattr(self, "show_vel_ridges", False) else "dots"
        return mode

    def _ridges_along_period(self):      # kept for compatibility
        return self._get_ridge_mode() != "dots"

    def _ridge_mode_changed(self, *args):
        print("Ridges:", self._get_ridge_mode())
        if self.tw_files.currentRow() >= 0:
            self.plot_seismogram()

    def _on_phase_mouse(self, event):
        if event.inaxes is getattr(self, "ph_axes", None) and event.x is not None:
            self._ph_mouse = (float(event.x), float(event.y))

    def select_branch_at_mouse(self, add=False):
        """Ctrl+B: select every point of the 2*pi branch nearest the mouse in the phase
        plot, the shaded 15 % extension included (Ctrl+Shift+B adds it to the selection)."""
        sels = getattr(self, "selectors_phase_vel", [])
        if not sels or getattr(self, "ph_point_branch", None) is None:
            return
        if getattr(self, "_ph_mouse", None) is None:
            print("Ctrl+B: move the mouse over the phase plot first")
            return
        sel = sels[-1]
        ax = self.ph_axes
        xy = ax.transData.transform(np.asarray(sel.xys, dtype=float))     # data -> pixels
        d2 = (xy[:, 0] - self._ph_mouse[0]) ** 2 + (xy[:, 1] - self._ph_mouse[1]) ** 2
        d2[~np.isfinite(d2)] = np.inf
        if not np.isfinite(d2).any():
            return
        j = self.ph_point_branch[int(np.argmin(d2))]
        idx = np.where(self.ph_point_branch == j)[0]
        if add and len(sel.ind):
            idx = np.unique(np.concatenate([np.asarray(sel.ind, dtype=int), idx]))
        sel.ind = idx
        fc = getattr(sel, "fc", None)
        if fc is None:
            fc = np.array(sel.collection.get_facecolors())
            if len(fc) == 1:
                fc = np.tile(fc, (len(sel.xys), 1))
            sel.fc = fc
        fc[:, -1] = getattr(sel, "alpha_other", 0.3)
        fc[idx, -1] = 1
        sel.collection.set_facecolors(fc)
        sel.collection.figure.canvas.draw_idle()
        print("Branch k = %d selected: %d points" % (j, len(idx)))

    def toggle_vel_ridges(self):
        """Ctrl+R: dots -> triangles -> both -> dots."""
        nxt = self._RIDGE_MODES[(self._RIDGE_MODES.index(self._get_ridge_mode()) + 1) % 3]
        cb = getattr(self, "ridgesAlongPeriodCB", None)
        if cb is not None and hasattr(cb, "setCheckState"):
            # Qt.CheckState taken from the widget itself (works with PyQt5 and PyQt6,
            # no module-level Qt import needed): 0 unchecked, 1 partial, 2 checked
            CS = type(cb.checkState())
            cb.setCheckState(CS({"dots": 0, "both": 1, "triangles": 2}[nxt]))   # redraws
            return
        if cb is not None and hasattr(cb, "setCurrentIndex"):
            cb.setCurrentIndex(self._RIDGE_MODES.index(nxt))                # redraws
            return
        self.ridge_mode = nxt
        self.show_vel_ridges = None
        self._ridge_mode_changed()

    def toggle_phase_match(self):
        """Ctrl+F: phase-matched filter from the current group-velocity pick (as CPS
        do_mft "Match"). With picks selected: (re)build the filter from them and redraw
        the cleaned trace (picks made on it refine the filter at the next Ctrl+F; the
        filter is always applied to the original trace). Without picks: back to the
        original trace."""
        T, U, _ = self.get_def_velocities(selector="group")
        if len(T) >= 3:
            self.pm_T = np.asarray(T, dtype=float)
            self.pm_U = np.asarray(U, dtype=float)
            self.pm_on = True
            self.pm_file = self._current_file()
            print("Phase match ON, built from", len(T), "group picks")
        elif getattr(self, "pm_on", False):
            self.pm_on = False
            print("Phase match OFF")
        else:
            md = MessageDialog(self)
            md.set_info_message("Phase match: select the group velocity first (lasso on the ridge), "
                                "then press Ctrl+F.")
            return
        if self.tw_files.currentRow() >= 0:
            self.plot_seismogram()

    CUSTOM = "custom"
    CUSTOM_SET = "custom: choose folder..."

    def _setup_custom_model(self):
        cb = getattr(self, "phaseMacthmodelCB", None)
        if cb is None:
            return
        for item in (self.CUSTOM, self.CUSTOM_SET):
            if cb.findText(item) < 0:
                cb.addItem(item)
        try:
            from isp.Gui import user_preferences
            self.custom_model_dir = user_preferences.value("custom_model_dir", "") or None
        except Exception:
            self.custom_model_dir = None
        cb.activated.connect(self._on_model_chosen)

    def _ask_custom_dir(self):
        d = pw.QFileDialog.getExistingDirectory(self, "Folder with the custom (per-path) models",
                                                self.custom_model_dir or "")
        if d:
            self.custom_model_dir = d
            try:
                from isp.Gui import user_preferences
                user_preferences.setValue("custom_model_dir", d)
            except Exception:
                pass
            print("Custom models:", d)
        return bool(d)

    def _on_model_chosen(self, *args):
        cb = self.phaseMacthmodelCB
        txt = cb.currentText()
        if txt == self.CUSTOM_SET or (txt == self.CUSTOM and not (self.custom_model_dir and
                                                                  os.path.isdir(self.custom_model_dir))):
            self._ask_custom_dir()
            if txt == self.CUSTOM_SET:
                cb.setCurrentIndex(cb.findText(self.CUSTOM))
        if self.tw_files.currentRow() >= 0:
            self.plot_seismogram()

    def _model_name(self):
        txt = self.phaseMacthmodelCB.currentText()
        return self.CUSTOM if txt.lower().startswith("custom") else txt

    def _custom_kwargs(self, tr=None):
        """custom_dir / file_name / pair for noise_processing (only used for "custom")."""
        name = self._current_file()
        if name is not None:
            name = os.path.basename(str(name))
        pair = None
        try:
            pair = (tr if tr is not None else self._last_tr).stats.station
        except Exception:
            pass
        return dict(custom_dir=getattr(self, "custom_model_dir", None), file_name=name, pair=pair)

    def _current_file(self):
        try:
            return self.tw_files.item(self.tw_files.currentRow(), 0).data(0)
        except Exception:
            return None

    def toggle_whitening(self):
        """Ctrl+W: same group-velocity analysis on the whitened / un-whitened EGF."""
        self.whiten_egf = not getattr(self, "whiten_egf", False)
        print("EGF whitening:", "ON" if self.whiten_egf else "OFF")
        if self.tw_files.currentRow() >= 0:
            self.plot_seismogram()

    def toggle_phase_view(self):
        """Ctrl+M: classic coloured 2*pi branches <-> branches unwrapped along the model."""
        self.phase_view_model = not getattr(self, "phase_view_model", False)
        print("Phase view:", "model-unwrapped branches" if self.phase_view_model else "classic branches")
        if getattr(self, "run_phase_vel_done", False):
            self.run_phase_vel()


    def open_disp_proj(self):
        self.project.show()
        self.project.signal_proj.connect(self.slot)

    @pyqtSlot()
    def slot(self):
        # now fill check boxes according to the keys
        self.refresh_checks()


    def save_to_project(self):
        md = MessageDialog(self)
        if isinstance(self.project.project_dispersion, dict):

            row = self.tw_files.currentRow()
            file = os.path.join(self.rootPathForm_2.text(), self.tw_files.item(row, 0).data(0))
            st = read(file)
            tr = st[0]
            dist = '{dist:.2f}'.format(dist=tr.stats.mseed['geodetic'][0] / 1000)
            azim = '{azim:.2f}'.format(azim=tr.stats.mseed['geodetic'][1])
            wave_type = tr.stats.channel

            id_phase = tr.stats.station+"_"+wave_type+"_"+"phv"
            id_group = tr.stats.station+"_"+wave_type+"_"+"dsp"

            # save info to the project
            # important modification 07/06/2024 loop over the data collections
            if len(self.period_grp) == 0 and len(self.group_vel_def) == 0 and self.run_group_vel_done:
                # This case is when just group velocity has been picked, becausue this action still was not done
                self.period_grp, self.group_vel_def, self.power = self.get_def_velocities(selector="group")

            else:
                # This case is when it has been picked group velocity and phase velocity
                # (previously was computed the group vel)
                self.period_phv, self.phase_vel_def, _ = self.get_def_velocities(selector="phase")

            # station coordinates, same layout as the existing project entries:
            # 'coords': [[lon1, lat1], [lon2, lat2]] (stack header: [lat1, lon1, lat2, lon2])
            coords = None
            try:
                c = tr.stats.mseed['coordinates']
                coords = [[float(c[1]), float(c[0])], [float(c[3]), float(c[2])]]
            except Exception:
                print("No station coordinates in the header of", file)

            if len(self.period_grp) and len(self.group_vel_def):
                # group velocity assigned to the instantaneous period at the ridge (CWT only)
                period_grp_save = np.asarray(self.period_grp, dtype=float)   # already instantaneous
                t_nom = getattr(self, "period_grp_nominal", None)
                if t_nom is None or len(t_nom) != len(period_grp_save):
                    t_nom = period_grp_save
                o = np.argsort(period_grp_save)
                self.project.project_dispersion[id_group] = {'period': [float(period_grp_save[i]) for i in o],
                                                             'velocity': [float(self.group_vel_def[i]) for i in o],
                                                             'geodetic': [dist, azim],
                                                             'power': [float(self.power[i]) for i in o],
                                                             'period_nominal': [float(t_nom[i]) for i in o],
                                                             'ridge_source': [
                                                                 {"dots": "along_velocity", "tri": "along_period", "blend": "blended"}.get(k, "other")
                                                                 for k in (lambda kk: [kk[i] for i in o] if kk is not None and len(kk) == len(period_grp_save) else ["dots"] * len(o))(getattr(self, "period_grp_kind", None))],
                                                             # measured with the corrected code (no zero-lag
                                                             # taper, sub-sample ridge): never re-correct
                                                             'group_vel_corrected': {'native': True,
                                                                                     'method': 'cwt_ridge_instantaneous_period',
                                                                                     'whitened': bool(getattr(self, "whiten_egf", False)),
                                                                                     'phase_matched': bool(getattr(self, "pm_on", False))}}
                if coords is not None:
                    self.project.project_dispersion[id_group]['coords'] = coords
                print("Saved Group Velocity: ", id_group)

            if len(self.period_phv) and len(self.phase_vel_def):
                self.project.project_dispersion[id_phase] = {'period': self.period_phv, 'velocity': self.phase_vel_def,
                                                             'geodetic': [dist, azim],
                                                             # measured with the corrected code: +pi/4,
                                                             # exact ridge phase. Any post-hoc fix must skip it.
                                                             'phase_vel_corrected': {'native': True,
                                                                                     'piover4': +1,
                                                                                     'method': 'cwt_exact_ridge_phase',
                                                                                     'whitened': bool(getattr(self, "whiten_egf", False)),
                                                                                     'phase_matched': bool(getattr(self, "pm_on", False))}}
                if coords is not None:
                    self.project.project_dispersion[id_phase]['coords'] = coords
                rng = getattr(self, "ph_picked_range", None)
                if rng is not None:
                    # phase points outside the picked group range rest on the automatic
                    # group pick of the extension (shaded in the plot)
                    self.project.project_dispersion[id_phase]['extended'] = [
                        bool(p < rng[0] or p > rng[1]) for p in self.period_phv]
                    self.project.project_dispersion[id_phase]['picked_period_range'] = list(rng)
                print("Saved Phase Velocity: ", id_phase)

            # saving stage

            file_to_store = open(self.project.current_project_file, "wb")
            pickle.dump(self.project.project_dispersion, file_to_store)
            print("Saved Dispersion measures at ", self.project.current_project_file)

            self.project.save_project2txt()
            #send check signal
            check = self.tw_files.cellWidget(self.tw_files.currentRow(), 3)
            check.setChecked(True)

            md.set_info_message("Saved Dispersion data Succesfully")
        else:
            md.set_error_message("Something went wrong, ", "Please check you have created a project "
                                                           "and it is loaded in memory")



    def remove_from_project(self):
        md = MessageDialog(self)
        if isinstance(self.project.project_dispersion, dict):
            # get info
            row = self.tw_files.currentRow()
            file = os.path.join(self.rootPathForm_2.text(), self.tw_files.item(row, 0).data(0))
            st = read(file)
            tr = st[0]
            wave_type = tr.stats.channel

            id_phase = tr.stats.station+"_"+wave_type+"_"+"phv"
            id_group = tr.stats.station+"_"+wave_type+"_"+"dsp"

            # remove info to the project
            if id_group in self.project.project_dispersion:
                self.project.project_dispersion.pop(id_group)
            if id_phase in self.project.project_dispersion:
                self.project.project_dispersion.pop(id_phase)
            print(self.project.project_dispersion)

            # saving stage

            # saving stage
            file_to_store = open(self.project.current_project_file, "wb")
            pickle.dump(self.project.project_dispersion, file_to_store)

            #send check signal
            check = self.tw_files.cellWidget(self.tw_files.currentRow(), 3)
            check.setChecked(False)

            md.set_info_message("Deleted data Succesfully")
        else:
            md.set_error_message("Something went wrong, ", "Please check you have creeated a project "
                                                           "and it is loaded in memory")


    def open_parameters_settings(self):
        self.parameters.show()

    def filter_error_message(self, msg):
        md = MessageDialog(self)
        md.set_info_message(msg)

    def onChange_root_path(self, value):

        """
        Fired every time the root_path is changed

        :param value: The path of the new directory.

        :return:
        """
        self.tw_files.clearContents()
        self.tw_files.setRowCount(0)
        if os.path.isdir(value):
            for file in os.listdir(value):
                try:
                    trace = read(value + '/' + file, format='H5')
                    self.tw_files.setRowCount(self.tw_files.rowCount() + 1)

                    dist = '{dist:.2f}'.format(dist =trace[0].stats.mseed['geodetic'][0]/1000)
                    azim = '{azim:.2f}'.format(azim =trace[0].stats.mseed['geodetic'][1])
                    dist_item = pw.QTableWidgetItem()
                    dist_item.setData(0, float(dist))
                    azim_item = pw.QTableWidgetItem()
                    azim_item.setData(0, float(azim))
                    self.tw_files.setItem(self.tw_files.rowCount() - 1, 0, pw.QTableWidgetItem(file))
                    self.tw_files.setItem(self.tw_files.rowCount() - 1, 1, dist_item)
                    self.tw_files.setItem(self.tw_files.rowCount() - 1, 2, azim_item)
                    check = pw.QCheckBox()
                    self.tw_files.setCellWidget(self.tw_files.rowCount() - 1, 3, check)

                except Exception:
                    pass

    def refresh_table(self):

        """
        Refresh the table, this is util when ou copy and paste new files. It is still not programmed a watcher

        :param value: The path of the new directory.

        :return:
        """

        self.tw_files.clearContents()
        self.tw_files.setRowCount(0)
        for file in os.listdir(self.rootPathForm_2.text()):
            try:
                trace = read(self.rootPathForm_2.text() + '/' + file, format='H5')
                self.tw_files.setRowCount(self.tw_files.rowCount() + 1)

                dist = '{dist:.2f}'.format(dist=trace[0].stats.mseed['geodetic'][0] / 1000)
                azim = '{azim:.2f}'.format(azim=trace[0].stats.mseed['geodetic'][1])
                dist_item = pw.QTableWidgetItem()
                dist_item.setData(0, float(dist))
                azim_item = pw.QTableWidgetItem()
                azim_item.setData(0, float(azim))
                self.tw_files.setItem(self.tw_files.rowCount() - 1, 0, pw.QTableWidgetItem(file))
                self.tw_files.setItem(self.tw_files.rowCount() - 1, 1, dist_item)
                self.tw_files.setItem(self.tw_files.rowCount() - 1, 2, azim_item)
                check = pw.QCheckBox()
                self.tw_files.setCellWidget(self.tw_files.rowCount() - 1, 3, check)

            except Exception:
                pass

    def refresh_checks(self):

        self.tw_files.clearContents()
        self.tw_files.setRowCount(0)
        for file in os.listdir(self.rootPathForm_2.text()):
            try:
                trace = read(self.rootPathForm_2.text() + '/' + file, format='H5')
                self.tw_files.setRowCount(self.tw_files.rowCount() + 1)

                dist = '{dist:.2f}'.format(dist=trace[0].stats.mseed['geodetic'][0] / 1000)
                azim = '{azim:.2f}'.format(azim=trace[0].stats.mseed['geodetic'][1])
                dist_item = pw.QTableWidgetItem()
                dist_item.setData(0, float(dist))
                azim_item = pw.QTableWidgetItem()
                azim_item.setData(0, float(azim))
                self.tw_files.setItem(self.tw_files.rowCount() - 1, 0, pw.QTableWidgetItem(file))
                self.tw_files.setItem(self.tw_files.rowCount() - 1, 1, dist_item)
                self.tw_files.setItem(self.tw_files.rowCount() - 1, 2, azim_item)
                check = pw.QCheckBox()
                self.tw_files.setCellWidget(self.tw_files.rowCount() - 1, 3, check)

                sta1 = file.split("_")[0]
                sta1 = sta1.split(".")[1]
                sta2 = file.split("_")[1]
                sta22 = sta2.split(".")[0]
                chn = sta2.split(".")[1]
                # name = sta1+"_"+sta22+"_"+chn
                for key in self.project.project_dispersion.keys():
                    #if re.search(rf"\b{re.escape(key)}\b", name, re.IGNORECASE):
                    sta1_check = key.split("_")[0]
                    sta2_check = key.split("_")[1]
                    chn_check = key.split("_")[2]
                    if sta1 == sta1_check and sta22 == sta2_check and chn == chn_check:
                        check.setChecked(True)
            except Exception:
                pass

    def onChange_file(self, file_path):
        # Called every time user select a different file
        pass

    def on_click_select_directory(self, bind: BindPyqtObject):
        if "darwin" == platform:
            dir_path = pw.QFileDialog.getExistingDirectory(self, 'Select Directory', bind.value)
        else:
            dir_path = pw.QFileDialog.getExistingDirectory(self, 'Select Directory', bind.value,
                                                           pw.QFileDialog.DontUseNativeDialog)
        if dir_path:
            bind.value = dir_path

    def on_click_select_file(self, bind: BindPyqtObject):
        selected = pw.QFileDialog.getOpenFileName(self, "Select metadata file")
        if isinstance(selected[0], str) and os.path.isfile(selected[0]):
            bind.value = selected[0]

    def find_indices(self, lst, condition):

        return [i for i, elem in enumerate(lst) if condition(elem)]

    def find_nearest(self, a, a0):
        "Element in nd array `a` closest to the scalar value `a0`"
        idx = np.abs(a - a0).argmin()
        return a.flat[idx], idx

    def stations_info(self):
        sd = []
        row = self.tw_files.currentRow()
        file = os.path.join(self.rootPathForm_2.text(), self.tw_files.item(row, 0).data(0))
        st = read(file)
        tr = st[0]
        sd.append([tr.stats.network, tr.stats.station, tr.stats.location, tr.stats.channel, tr.stats.starttime,
                       tr.stats.endtime, tr.stats.sampling_rate, tr.stats.npts])

        self._stations_info = StationsInfo(sd, check= False)
        self._stations_info.show()


    @property
    def trace(self):
        row = self.tw_files.currentRow()

        return ObspyUtil.get_tracer_from_file(self.tw_files.item(row, 0).data(0))

    def get_data(self):
        parameters = self.parameters.getParameters()
        row = self.tw_files.currentRow()
        file = os.path.join(self.rootPathForm_2.text(),self.tw_files.item(row, 0).data(0))
        try:

            sd = SeismogramDataAdvanced(file_path = file)
            tr = sd.get_waveform_advanced(parameters, {}, filter_error_callback=self.filter_error_message)
            t = tr.times()

            return tr, t
        except:
            return []

    def convert_2_vel(self, tr):

        geodetic = tr.stats.mseed['geodetic']
        dist = geodetic[0]

        return dist


    def _clean_lasso(self):

        if len(self.selectors_group_vel) > 0:
            del self.selectors_group_vel
            gc.collect()

        if len(self.selectors_phase_vel) > 0:
            del self.selectors_phase_vel
            gc.collect()

        self.selectors_group_vel = []
        self.selectors_phase_vel = []


    #@AsycTime.run_async()
    def plot_seismogram(self):

        self.period_grp = []
        self.group_vel_def = []
        self.period_phv = []
        self.phase_vel_def = []

        self.run_group_vel_done = True
        self.run_phase_vel_done = False
        self._clean_lasso()

        modes = ["fundamental", "first"]
        feature = ["-.", "-"]
        [tr1, t] = self.get_data()
        tr = tr1.copy()
        fs = tr1.stats.sampling_rate

        selection = self.time_frequencyCB.currentText()
        # one-sided trace with sample 0 at the zero lag (ISP crossstack: odd length,
        # zero lag at n//2 + 1; SurfQuakeCore: even length, n//2). The same zero-lag
        # sample is used for Causal, Acausal and Both (the old Causal/Acausal trims
        # rounded half a sample).
        branch = self.causalCB.currentText()
        data2 = tr1.data
        if getattr(self, "whiten_egf", False):
            # zero-phase whitening of the two-sided EGF over the analysed band
            data2 = dcore.whiten(tr1.data, fs, 1.0 / self.period_max_cwtDB.value(),
                                 1.0 / self.period_min_cwtDB.value())
        tr.data = dcore.fold(data2, branch=branch if branch in ("Causal", "Acausal") else "Both")
        # taper only the END of the one-sided trace. The CWT used to taper 5 % at both
        # ends; at the start (zero lag) that delays early arrivals: at 130 km the group
        # velocity came out 6 % (10 s) to 23 % (30 s) too low.
        tr.data = dcore.end_taper(tr.data, 0.05)
        self.cwt_tf = None          # complex CWT of the folded trace (CWT path only)

        # 15-01-2025
        # get dispersion curve
        ns = noise_processing(tr)
        self._last_tr = tr
        if self._model_name() == self.CUSTOM:
            all_curves = ns.get_disp(self.typeCB.currentText(), self.CUSTOM, **self._custom_kwargs(tr))
        else:
            all_curves = ns.get_disp(self.typeCB.currentText(), self._model_name())
        self.all_curves = all_curves
        if self._model_name() == self.CUSTOM and not all_curves:
            print("Custom model: no curves for this pair -> no reference curves shown")


        if self.phase_matchCB.isChecked():
            distance = tr.stats.mseed['geodetic'][0]
            ns = noise_processing(tr)
            try:
                kw = self._custom_kwargs(tr) if self._model_name() == self.CUSTOM else {}
                tr_filtered = ns.phase_matched_filter(self.typeCB.currentText(),
                      self._model_name(), distance, filter_parameter=self.phaseMatchCB.value(), **kw)
                tr.data = tr_filtered.data
            except FileNotFoundError as e:
                print("Model phase match not applied:", e)

        if getattr(self, "pm_on", False) and self._current_file() != getattr(self, "pm_file", None):
            self.pm_on = False           # the filter belongs to another pair
            print("Phase match OFF (new pair)")
        if getattr(self, "pm_on", False) and getattr(self, "pm_T", None) is not None:
            # phase-matched filter from the user's own group pick (Ctrl+F, CPS "Match")
            try:
                tr.data, _, _ = dcore.phase_match_clean(tr.data, fs, tr.stats.mseed['geodetic'][0] / 1000.,
                                                        self.pm_T, self.pm_U)
            except Exception as e:
                print("Phase match not applied:", e)

        if selection == "Continuous Wavelet Transform":

            nf = self.atomsSB.value()
            f_min = 1/self.period_max_cwtDB.value()
            f_max = 1/self.period_min_cwtDB.value()
            wmin = self.wminSB.value()
            wmax = self.wminSB.value()      # constant number of cycles (wmaxSB is not used)
            npts = len(tr.data)
            t = np.arange(npts) / fs        # was linspace(0, dt*npts, npts): spacing dt*N/(N-1)
            cw = ConvolveWaveletScipy(tr)
            wavelet=self.wavelet_typeCB.currentText()

            m = self.wavelets_param.value()

            # Half-length of the wavelet kernel in SECONDS: 4 sigma of the longest Morlet
            # (sigma_t = cycles / (2 pi f)). It was int(fs/f_min), i.e. it scaled with the
            # sampling rate: fine at 5 Hz (5x the longest period) but at 1 Hz it cut the
            # long-period wavelets at about 1 sigma (CPS synthetic: ridges up to 0.4 km/s off
            # at 25-40 s).
            tt = max(fs / f_min, 4.0 * max(wmin, wmax) / (2.0 * np.pi * f_min))
            cw.setup_wavelet(wmin=wmin, wmax=wmax, tt=tt, fmin=f_min, fmax=f_max, nf=nf,
                                 use_wavelet=wavelet, m=m, decimate=False, taper=0)

            scalogram2 = cw.scalogram()      # complex CWT, rows = ascending frequency
            # keep the full complex CWT for the phase: read exactly at the group arrival
            self.cwt_tf = np.asarray(scalogram2) if wavelet == "Morlet" else None
            self.cwt_freqs = np.asarray(cw._frex, dtype=float)
            self.cwt_t = t

            x, y = np.meshgrid(t, self.cwt_freqs)
            # chop cero division
            dist = self.convert_2_vel(tr)
            vel = (dist / (x[:, 1:] * 1000))
            min_time_idx = fs * (dist / (self.max_velDB.value() * 1000))
            min_time_idx = int(min_time_idx)
            max_time_idx = fs * (dist / (self.min_velDB.value() * 1000))
            max_time_idx = int(max_time_idx)
            period = 1 / y[:, 1:]
            scalogram2 = scalogram2[:, 1:]
            min_vel, max_vel = self.min_velDB.value(), self.max_velDB.value()

            if self.ftCB.isChecked():

                min_vel, idx_min_vel = self.find_nearest(vel[0, :], self.min_velDB.value())
                max_vel, idx_max_vel = self.find_nearest(vel[0, :], self.max_velDB.value())
                vel = vel[:, idx_max_vel:idx_min_vel]
                period = period[:, idx_max_vel:idx_min_vel]
                scalogram2 = scalogram2[:, idx_max_vel:idx_min_vel]
            self.min_vel = min_vel
            self.max_vel = max_vel

            # power: global dB (kept for the 'power' saved with the picks, as before) and
            # dB per period inside the velocity window (display and ridges): weak periods
            # are no longer pushed below the threshold by the strongest one.
            power = np.abs(scalogram2) ** 2
            in_win = (vel[0, :] >= self.min_velDB.value()) & (vel[0, :] <= self.max_velDB.value())
            if not in_win.any():
                in_win[:] = True
            ref = np.max(power[:, in_win], axis=1, keepdims=True)
            global_db = 10. * np.log10(np.maximum(power, 1e-30) / np.max(power[:, in_win]))
            if getattr(self, "normCB", None) is not None and self.normCB.isChecked():
                scalogram2 = 10. * np.log10(np.maximum(power, 1e-30) / np.maximum(ref, 1e-30))
            else:
                scalogram2 = global_db.copy()  # global maximum instead of per period

            # per-row reference of the displayed map (whatever normalisation is chosen
            # above: per period or global), so automatic tracking sees the same maxima
            kmax = np.argmax(np.where(in_win[None, :], power, -np.inf), axis=1)
            rr = np.arange(power.shape[0])
            self.cwt_row_ref = power[rr, kmax] / 10.0 ** (scalogram2[rr, kmax] / 10.0)
            global_db = np.clip(global_db, a_min=self.minlevelCB.value(), a_max=0)
            scalogram2 = np.clip(scalogram2, a_min=self.minlevelCB.value(), a_max=0)
            min_cwt = self.minlevelCB.value()
            max_cwt = 0

            # flips
            scalogram2 = np.flipud(np.fliplr(scalogram2.T))
            self.scalogram_display = scalogram2
            self.scalogram2 = np.flipud(np.fliplr(global_db.T))   # power saved with the picks

            vel = vel.T
            vel = np.flipud(vel)
            self.vel = vel
            self.vel_single = vel[:,0]


            period = period.T
            period = np.fliplr(period)
            self.period_single = period[0,:]
            # extract ridge, then refine every peak to sub-sample precision (parabola in
            # dB). The velocity grid comes from time samples: at 5 Hz and ~130 km a grid
            # step is ~1 % in velocity.

            distance = self.dist_ridgDB.value()*vel.shape[0]/(max_vel-min_vel)
            height = (self.minlevelCB.value(),0)
            ridges, peaks, group_vel = self.find_ridges(scalogram2, vel, height, distance, self.numridgeSB.value())
            for k in range(group_vel.shape[0]):
                for j in range(group_vel.shape[1]):
                    if np.isfinite(ridges[k, j]):
                        xi = dcore.parabolic_offset(scalogram2[:, j], int(ridges[k, j]))
                        group_vel[k, j] = dcore.value_at_fractional_index(self.vel_single, xi)

            self.t = dist/(1000*vel)
            self.dist = dist/1000

            # Plot
            self.ax_seism1.cla()
            self.ax_seism1.plot(tr.data, tr.times(), linewidth=0.5)
            self.ax_seism1.plot(tr.data[min_time_idx:max_time_idx],
                                tr.times()[min_time_idx:max_time_idx],
                                color='red', linewidth=0.5)

            self.ax_seism1.set_xlabel("Amplitude")
            self.ax_seism1.set_ylabel("Time (s)")
            self.canvas_plot1.clear()

            self.canvas_plot1.plot_contour(period, vel, scalogram2, axes_index=0, levels=100, clabel="Power [dB]",
                        cmap=plt.get_cmap("jet"), vmin=min_cwt, vmax=max_cwt, antialiased=True, xscale="log",
                                           show_colorbar=False)
            # curve already saved in the project for this pair (e.g. the automatic re-pick)
            self._overlay_saved(tr, "dsp", self.canvas_plot1.get_axe(0))
            self._draw_far_field(self.canvas_plot1.get_axe(0), dist / 1000.)


            for i, mode in enumerate(modes):
                if mode not in all_curves:
                    continue
                T = all_curves[mode]["period"]
                vel = all_curves[mode]["U"]
                self.canvas_plot1.plot(T, vel, axes_index=0, clear_plot=False,
                                       color="gray", linewidth=1.0, linestyle=feature[i], label=mode)

            info = (self.typeCB.currentText() + " Fundamental mode " + "-.-" + "\n" + self.typeCB.currentText()
                    + " First mode " + "-")
            self.canvas_plot1.set_plot_label(0, info)
            self.canvas_plot1.set_xlabel(0, "Period (s)")
            self.canvas_plot1.set_ylabel(0, "Group Velocity (km/s)")
            dist = '{dist:.1f}'.format(dist=tr.stats.mseed['geodetic'][0] / 1000)
            azim = '{azim:.1f}'.format(azim=tr.stats.mseed['geodetic'][1])
            self.label_stats = tr.stats.station + "_" + tr.stats.channel +" Dist "+ str(dist) + " Azim "+str(azim)
            if getattr(self, "whiten_egf", False):
                self.label_stats += "  [whitened]"
            if getattr(self, "pm_on", False):
                self.label_stats += "  [phase-matched]"
            self.canvas_plot1.set_disp_label(0, self.label_stats)

            # Plot ridges and create lasso selectors

            self.selectors_group_vel = []
            self.group_vel = group_vel
            self.periods = period[0, :]
            ax = self.canvas_plot1.get_axe(0)

            # Ridges are drawn at the INSTANTANEOUS period of the CWT at the ridge (what is
            # saved). On steep branches (water layer) the maximum along velocity at a fixed
            # nominal period breaks into a comb of maxima spread over 1-2 km/s; at their
            # instantaneous period they fall on the dispersion curve (CPS synthetic, 500 km:
            # period error 2.5 % -> 0.6 % at the same U).
            mode = self._get_ridge_mode()
            along_period = mode in ("triangles", "both")
            for k in range(self.numridgeSB.value() if mode in ("dots", "both") else 0):
                Ti = self._instantaneous_periods(self.periods, self.group_vel[k])
                pts = ax.scatter(Ti, self.group_vel[k], c=self.colors[k % len(self.colors)], marker=".", s=60)
                sel = CollectionLassoSelector(ax, pts, [0.5, 0., 0.5, 1.])
                sel.T_nominal = np.asarray(self.periods, dtype=float)
                sel.kind = "dots"
                self.selectors_group_vel.append(sel)

            # Ridges searched along PERIOD at each velocity (magenta triangles). On a steep
            # branch the maximum along period is sharp where the maximum along velocity is
            # not: one clean point per velocity sample. Checkbox / Ctrl+R selects the set.
            if along_period and getattr(self, "cwt_tf", None) is not None:
                Tn_r, U_r = [], []
                for i_v in range(scalogram2.shape[0]):
                    row = scalogram2[i_v, :]
                    pk, _ = find_peaks(row, height=(self.minlevelCB.value() + 1e-6, 0))
                    for i_p in pk:
                        Tn_r.append(self.period_single[i_p])
                        U_r.append(self.vel_single[i_v])
                if len(Tn_r):
                    Tn_r = np.asarray(Tn_r, dtype=float)
                    U_r = np.asarray(U_r, dtype=float)
                    Ti_r = self._instantaneous_periods(Tn_r, U_r)
                    pts = ax.scatter(Ti_r, U_r, c="magenta", marker="^", s=14, edgecolors="none")
                    sel = CollectionLassoSelector(ax, pts, [0.5, 0., 0.5, 1.])
                    sel.T_nominal = Tn_r
                    sel.kind = "tri"
                    self.selectors_group_vel.append(sel)


        if selection == "Hilbert-Multiband":

            f_min = 1 / self.period_max_mtDB.value()
            f_max = 1/ self.period_min_mtDB.value()

            npts = len(tr.data)
            t = np.linspace(0, tr.stats.delta * npts, npts)
            hg = hilbert_gauss(tr, f_min, f_max, self.freq_resDB.value())
            scalogram2, phase, inst_freq, inst_freq_hz, f = hg.compute_filter_bank()
            inst_freq = inst_freq_hz
            scalogram2 = hg.envelope_db()

            x, y = np.meshgrid(t, f[0:-1])

            # chop cero division
            dist = self.convert_2_vel(tr)
            vel = (dist / (x[:, 1:] * 1000))
            min_time_idx = fs * (dist / (self.max_velDB.value() * 1000))
            min_time_idx = int(min_time_idx)
            max_time_idx = fs * (dist / (self.min_velDB.value() * 1000))
            max_time_idx = int(max_time_idx)
            period = 1 / y[:, 1:]
            scalogram2 = scalogram2[:, 1:]

            min_vel, max_vel = self.min_velDB.value(), self.max_velDB.value()
            if self.ftCB.isChecked():
                min_vel, idx_min_vel = self.find_nearest(vel[0, :], self.min_velDB.value())
                max_vel, idx_max_vel = self.find_nearest(vel[0, :], self.max_velDB.value())
                vel = vel[:, idx_max_vel:idx_min_vel]
                period = period[:, idx_max_vel:idx_min_vel]
                scalogram2 = scalogram2[:, idx_max_vel:idx_min_vel]
                phase = phase[:, idx_max_vel:idx_min_vel]
                inst_freq = inst_freq[:, idx_max_vel:idx_min_vel]
            self.min_vel = min_vel
            self.max_vel = max_vel

            scalogram2 = np.clip(scalogram2, a_min=self.minlevelCB.value(), a_max=0)
            min_cwt = self.minlevelCB.value()
            max_cwt = 0

            # flips
            scalogram2 = scalogram2.T
            scalogram2 = np.fliplr(scalogram2)
            scalogram2 = np.flipud(scalogram2)
            self.scalogram2 = scalogram2

            phase = phase.T
            phase = np.fliplr(phase)
            phase = np.flipud(phase)
            self.phase = phase

            inst_freq = inst_freq.T
            inst_freq = np.fliplr(inst_freq)
            inst_freq = np.flipud(inst_freq)
            self.inst_freq = inst_freq

            vel = vel.T
            vel = np.flipud(vel)
            self.vel = vel
            self.vel_single = vel[:, 0]

            period = period.T
            period = np.fliplr(period)
            self.period_single = period[0, :]

            # extract ridge

            distance = self.dist_ridgDB.value() * vel.shape[0] / (max_vel - min_vel)
            height = (self.minlevelCB.value(), 0)
            ridges, peaks, group_vel = self.find_ridges(scalogram2, vel, height, distance, self.numridgeSB.value())

            self.t = dist / (1000 * vel)
            self.dist = dist / 1000

            # Plot
            self.ax_seism1.cla()
            self.ax_seism1.plot(tr.data, tr.times() / tr.stats.sampling_rate, linewidth=0.5)
            self.ax_seism1.plot(tr.data[min_time_idx:max_time_idx],
                                tr.times()[min_time_idx:max_time_idx] / tr.stats.sampling_rate,
                                color='red', linewidth=0.5)

            self.ax_seism1.set_xlabel("Amplitude")
            self.ax_seism1.set_ylabel("Time (s)")
            self.canvas_plot1.clear()
            self.canvas_plot1.plot_contour(period, vel, scalogram2, axes_index=1, levels=100, clabel="Power [dB]",
                                           cmap=plt.get_cmap("jet"), vmin=min_cwt, vmax=max_cwt, antialiased=True,
                                           xscale="log")

            self.canvas_plot1.set_xlabel(1, "Period (s)")
            self.canvas_plot1.set_ylabel(1, "Group Velocity (km/s)")

            # TODO: duplicated with CWT, should be common
            # Plot ridges and create lasso selectors

            self.selectors_group_vel = []
            self.group_vel = group_vel
            self.periods = period[0, :]
            ax = self.canvas_plot1.get_axe(1)

            for k in range(self.numridgeSB.value()):

                pts = ax.scatter(self.periods, self.group_vel[k], c=self.colors[k % len(self.colors)], marker=".", s=60)
                self.selectors_group_vel.append(CollectionLassoSelector(ax, pts, [0.5, 0., 0.5, 1.]))


    def run_phase_vel(self):
        # create the message box only when there is a message (an unused one shows up empty)
        if getattr(self, "cwt_tf", None) is None:
            md = MessageDialog(self)
            md.set_info_message("Phase velocity needs the Continuous Wavelet Transform with the Morlet "
                                "wavelet (the phase of the other options is not calibrated).")
            return
        self.run_group_vel_done = False
        self.run_phase_vel_done = True
        self.period_phv = []
        self.phase_vel_def = []

        # save info from collection
        self.period_grp, self.group_vel_def, self.power = self.get_def_velocities(selector="group")
        if len(self.period_grp) == 0:
            md = MessageDialog(self)
            md.set_info_message("Select the group velocity first (lasso on the ridge).")
            return

        # group picks + automatic extension (15 % in period on both sides) for the phase
        self._build_phase_input()
        phase_vel_array, j_values = self.phase_velocity()

        ax2 = self.canvas_plot1.get_axe(0)
        ax2.cla()

        self.selectors_phase_vel = []
        self.phase_vel = []

        model_view = getattr(self, "phase_view_model", False)
        cmap = plt.get_cmap("tab10")
        U = np.asarray(self.ph_U, dtype=float)
        dense = len(j_values) > 12           # many branches (large c/U): smaller dots
        s_small, s_big = (12, 40) if dense else (45, 90)
        # ALL branches go into ONE scatter with ONE lasso: a LassoSelector per branch
        # (tens of them over water layers) made the lasso crawl, since every selector
        # redraws on each mouse move.
        Tg = np.asarray(self.ph_T, dtype=float)
        xs, ys, cols, sizes, bj = [], [], [], [], []
        for i, j in enumerate(j_values):
            c = phase_vel_array[i, :]
            ok = np.isfinite(c)
            if not ok.any():
                continue
            if model_view:
                # branch 0 (big dots) is the one nearest the reference model. Greyed:
                # c < U or c > 3 U (c/U reaches 2-3 over water layers).
                with np.errstate(invalid="ignore"):
                    ratio = c / U
                plausible = (ratio >= 1.0) & (ratio <= 3.0)
                col = [cmap(i % 10) if p else (0.75, 0.75, 0.75, 1.0) for p in plausible[ok]]
                sz = [s_big if j == 0 else s_small] * int(ok.sum())
            else:
                # classic view: one colour per k, phase as measured (wrapped)
                col = [cmap(i % 10)] * int(ok.sum())
                sz = [s_small if dense else 60] * int(ok.sum())
            xs.extend(Tg[ok]); ys.extend(c[ok]); cols.extend(col); sizes.extend(sz)
            q = getattr(self, "ph_cont_offset", None)
            q = q[ok] if q is not None and len(q) == len(ok) else 0
            bj.extend(list(int(j) + np.asarray(q, dtype=int) * np.ones(int(ok.sum()), dtype=int)))
        self.ph_point_branch = np.asarray(bj, dtype=int)   # branch k of every phase point
        self.ph_axes = ax2
        if len(xs):
            pts = ax2.scatter(xs, ys, marker=".", s=sizes, c=cols)
            self.selectors_phase_vel.append(CollectionLassoSelector(ax2, pts, [0.5, 0., 0.5, 1.]))
        # remember the mouse position over the phase plot (Ctrl+B selects the branch there)
        canvas = ax2.figure.canvas
        if getattr(self, "_ph_motion_cid", None) is not None:
            try:
                canvas.mpl_disconnect(self._ph_motion_cid)
            except Exception:
                pass
        self._ph_mouse = None
        self._ph_motion_cid = canvas.mpl_connect("motion_notify_event", self._on_phase_mouse)

        # plotting corresponding group vel (picked) and the automatic extension (dotted)
        self.canvas_plot1.plot(self.period_grp,  self.group_vel_def, axes_index=0, clear_plot=False,
                                linewidth=1.0, linestyle="-.", label="Ref. Group Velocity")
        # plausibility guides for the fundamental mode: c = U and c = 3 U (phase faster
        # than group, c/U up to ~3 over water layers); do not pick outside them
        o = np.argsort(self.ph_T)
        Tg_s, Ug_s = np.asarray(self.ph_T)[o], np.asarray(self.ph_U)[o]
        ax2.plot(Tg_s, Ug_s, color="0.35", lw=1.0, ls=":", zorder=1, label="c = U")
        ax2.plot(Tg_s, 3.0 * Ug_s, color="0.35", lw=1.0, ls="--", zorder=1, label="c = 3U")
        ax2.fill_between(Tg_s, Ug_s, 3.0 * Ug_s, color="0.85", alpha=0.25, lw=0, zorder=0)
        ext = np.asarray(self.ph_ext, dtype=bool)
        if ext.any():
            ax2.plot(np.asarray(self.ph_T)[ext], np.asarray(self.ph_U)[ext], ".", color="k", ms=3,
                     label="auto group pick (extension)")
            # shade the extension: phase there rests on an automatic group pick
            for lo, hi in self.ph_ext_ranges:
                ax2.axvspan(lo, hi, color="0.5", alpha=0.15, lw=0, zorder=0)

        ax2.set_xscale('log')

        modes = ["fundamental", "first"]
        feature = ["-.", "-"]

        all_curves = getattr(self, "all_curves", None) or {}
        for i, mode in enumerate(modes):
            if mode not in all_curves:
                continue
            T = all_curves[mode]["period"]
            vel = all_curves[mode]["PHV"]
            self.canvas_plot1.plot(T, vel, axes_index=0, clear_plot=False,
                                   color="gray", linewidth=1.0, linestyle=feature[i], label=mode)

        self._draw_far_field(ax2, self.dist)
        # curve already saved in the project for this pair (e.g. the automatic re-pick)
        row = self.tw_files.currentRow()
        try:
            tr_saved = read(os.path.join(self.rootPathForm_2.text(), self.tw_files.item(row, 0).data(0)))[0]
            self._overlay_saved(tr_saved, "phv", ax2)
        except Exception:
            pass

        info = (self.typeCB.currentText() + " Fundamental mode " + "-.-" + "\n" + self.typeCB.currentText()
                + " First mode " + "-")
        if model_view:
            info += "\nModel-unwrapped (Ctrl+M): big dots = branch nearest the model; grey: c/U outside [1, 3]"
        else:
            info += "\nClassic 2pi branches (Ctrl+M: unwrap along the model)"

        self.canvas_plot1.set_plot_label(0, info)
        self.canvas_plot1.set_xlabel(0, "Period (s)")
        self.canvas_plot1.set_ylabel(0, "Phase Velocity (km/s)")


        if self.ftCB.isChecked():
          ax2.set_xlim(self.period_min_cwtDB.value(), self.period_max_cwtDB.value())
          ax2.set_ylim(self.min_vel, self.max_vel)
    #
        self.canvas_plot1.set_xlabel(0, "Period (s)")
        self.canvas_plot1.set_ylabel(0, "Phase Velocity (km/s)")
        self.canvas_plot1.set_disp_label(0, self.label_stats)


    def phase_velocity(self, n_branches=10):
        """Phase-velocity candidates for the picked group velocities.

        For each picked (T, U): the CWT phase is read exactly at t_g = dist/U on the
        row of the nominal period of the pick, and omega is that of the instantaneous
        period (on steep branches the nominal period gives the wrong omega; CPS
        synthetic: 0.2-0.3 % with the instantaneous period), and
            c_k = omega*dist / (omega*t_g + phi + pi/4 + 2*pi*k)
        (+pi/4: correlation as stacked; checked on synthetic noise correlations).
        Branches are made continuous across period (see dispersion_core)."""
        self.periods_now = []
        self.solutions = []
        if getattr(self, "ph_T", None) is not None:
            T = np.asarray(self.ph_T, dtype=float)             # instantaneous period
            U = np.asarray(self.ph_U, dtype=float)
            Tn = np.asarray(self.ph_Tn, dtype=float)
        else:
            T = np.asarray(self.period_grp, dtype=float)
            U = np.asarray(self.group_vel_def, dtype=float)
            Tn = getattr(self, "period_grp_nominal", None)
            Tn = np.asarray(Tn, dtype=float) if Tn is not None and len(Tn) == len(T) else T
        phi = np.full(len(T), np.nan)
        for j in range(len(T)):
            row = int(np.argmin(np.abs(self.cwt_freqs - 1.0 / Tn[j])))
            phi[j] = dcore.phase_at_time(self.cwt_tf[row], self.cwt_freqs[row], self.cwt_t, self.dist / U[j])
        c_ref_T = c_ref = None
        curves = getattr(self, "all_curves", None)
        if curves and "fundamental" in curves:
            c_ref_T = np.asarray(curves["fundamental"]["period"], dtype=float)
            c_ref = np.asarray(curves["fundamental"]["PHV"], dtype=float)
            okr = np.isfinite(c_ref_T) & np.isfinite(c_ref)          # custom files: empty fields
            c_ref_T, c_ref = (c_ref_T[okr], c_ref[okr]) if okr.sum() >= 2 else (None, None)
        branches, j_values, _ = dcore.phase_velocity_branches(T, U, phi, self.dist, piover4=+1.0,
                                                              c_ref_periods=c_ref_T, c_ref=c_ref,
                                                              n_branches=n_branches,
                                                              continuous=getattr(self, "phase_view_model", False),
                                                              c_window=self._phase_window())
        # continuous identity of each displayed branch point (Ctrl+B): in the classic view
        # the label k jumps where the phase wraps; q = (X - S_continuous) / 2 pi per point
        # turns it into the label of the continuous (unwrapped) branch
        try:
            kw = dict(piover4=+1.0, c_ref_periods=c_ref_T, c_ref=c_ref, n_branches=1)
            c_cls, _, _ = dcore.phase_velocity_branches(T, U, phi, self.dist, continuous=False, **kw)
            c_cnt, _, _ = dcore.phase_velocity_branches(T, U, phi, self.dist, continuous=True, **kw)
            om = 2.0 * np.pi / T
            with np.errstate(invalid="ignore", divide="ignore"):
                q = (om * self.dist / c_cls[0] - om * self.dist / c_cnt[0]) / (2.0 * np.pi)
            self.ph_cont_offset = np.where(np.isfinite(q), np.round(q), 0).astype(int)
            if getattr(self, "phase_view_model", False):
                self.ph_cont_offset[:] = 0     # displayed branches are already continuous
        except Exception:
            self.ph_cont_offset = np.zeros(len(T), dtype=int)
        return branches, j_values

    # fraction of the picked period range added on each side for the phase velocity
    phase_extension = 0.15

    def _build_phase_input(self):
        """Group picks + automatic extension used for the phase velocity.

        Beyond the picked period range, by `phase_extension` (15 %) on each side, the
        group arrival is tracked automatically along the CWT ridge, starting from the
        shortest / longest pick (strongest maximum within +-8 % in time of the previous
        row, stop where it vanishes). The phase velocity hardly depends on the exact
        arrival (the phase is stationary along the ridge), so it stays usable where the
        group velocity is not. The picked group velocity itself is not changed or saved
        with these points; they are flagged and shaded in the phase plot.
        """
        T = np.asarray(self.period_grp, dtype=float)
        U = np.asarray(self.group_vel_def, dtype=float)
        Tn = getattr(self, "period_grp_nominal", None)
        Tn = np.asarray(Tn, dtype=float) if Tn is not None and len(Tn) == len(T) else T.copy()
        ext_T, ext_U, ext_Tn, ranges = [], [], [], []
        frac = float(getattr(self, "phase_extension", 0.15))
        if frac > 0 and len(T) and getattr(self, "cwt_tf", None) is not None:
            for side in ("short", "long"):
                # edge pick (instantaneous period) and local slope d ln U / d ln T there
                order = np.argsort(T)
                near = order[:10] if side == "short" else order[-10:]
                j = int(near[0]) if side == "short" else int(near[-1])
                slope_UT = 0.0
                if np.ptp(np.log(T[near])) > 0:
                    slope_UT = float(np.polyfit(np.log(T[near]), np.log(U[near]), 1)[0])
                f0 = 1.0 / Tn[j]
                f_stop = (1.0 + frac) * f0 if side == "short" else f0 / (1.0 + frac)
                tn, u = self._track_extension(side, f0, self.dist / U[j], f_stop, slope_UT)
                if len(tn) == 0:
                    continue
                ok = (u >= self.min_vel) & (u <= self.max_vel) if hasattr(self, "min_vel") else np.ones(len(u), bool)
                tn, u = tn[ok], u[ok]
                if len(tn) == 0:
                    continue
                ti = self._instantaneous_periods(tn, u)
                keep = ((ti < T.min()) & (ti >= T.min() / (1.0 + frac)) if side == "short"
                        else (ti > T.max()) & (ti <= T.max() * (1.0 + frac)))
                ti, u, tn = ti[keep], u[keep], tn[keep]
                if len(ti) == 0:
                    continue
                ext_T.extend(ti); ext_U.extend(u); ext_Tn.extend(tn)
                ranges.append((ti.min(), T.min()) if side == "short" else (T.max(), ti.max()))
        self.ph_T = np.concatenate([T, ext_T])
        self.ph_U = np.concatenate([U, ext_U])
        self.ph_Tn = np.concatenate([Tn, ext_Tn])
        self.ph_ext = np.concatenate([np.zeros(len(T), bool), np.ones(len(ext_T), bool)])
        self.ph_ext_ranges = ranges
        self.ph_picked_range = (float(T.min()), float(T.max())) if len(T) else None

    def _track_extension(self, side, f0, t0, f_stop, slope_UT):
        """Automatic group pick beyond one edge of the picks: the ridge is followed along
        time (maximum along period, steep branches) or row by row (maximum along time,
        gentle branches); the one that reaches further is kept and, if it stops short of
        f_stop, continued from its last point with the other. Returns nominal periods and
        group velocities."""
        row_ref = getattr(self, "cwt_row_ref", None)

        def by_time(f_a, t_a, slope):
            k0 = int(np.argmin(np.abs(self.cwt_t - t_a)))
            direction = (1 if side == "short" else -1) * (1 if slope >= 0 else -1)
            trk = dcore.track_ridge_time(self.cwt_tf, self.cwt_freqs, self.cwt_t, k0, f_a,
                                         f_stop, direction, row_ref=row_ref)
            return [(1.0 / fr, tp) for fr, tp in trk]

        def by_row(f_a, t_a, slope):
            row0 = int(np.argmin(np.abs(self.cwt_freqs - f_a)))
            trk = dcore.track_ridge(self.cwt_tf, self.cwt_freqs, self.cwt_t, row0, t_a,
                                    f_stop, slope=-slope)
            return [(1.0 / self.cwt_freqs[r], tp) for r, tp in trk]

        def reach(trk):          # how far (in nominal period) a track got
            if not trk:
                return 0.0
            tn = np.array([p for p, _ in trk])
            return float(np.log(1.0 / (f0 * tn.min())) if side == "short" else np.log(f0 * tn.max()))

        first, second = (by_time, by_row) if abs(slope_UT) > 1.0 else (by_row, by_time)
        trk = max((first(f0, t0, slope_UT), second(f0, t0, slope_UT)), key=reach)
        if trk and reach(trk) < np.log(f_stop / f0 if side == "short" else f0 / f_stop) * 0.95:
            # continue from the last point with both methods, keep the longer
            Tl, tl = trk[-1]
            pts = np.array(trk[-6:])
            slope = slope_UT
            if len(pts) >= 3 and np.ptp(np.log(pts[:, 0])) > 0:
                slope = float(np.polyfit(np.log(pts[:, 0]), np.log(self.dist / pts[:, 1]), 1)[0])
            more = max((by_time(1.0 / Tl, tl, slope), by_row(1.0 / Tl, tl, slope)), key=reach)
            trk = trk + more
        tn = np.array([p for p, _ in trk])
        u = np.array([self.dist / tp for _, tp in trk])
        return tn, u

    def _phase_window(self):
        """Phase velocities drawn: every 2*pi branch inside [min group velocity, 1.3 x max
        group velocity of the window]. Over water layers c/U reaches 2-3, so the true
        branch can be tens of cycles from the one with c ~ U: a fixed set of 10 branches
        around it misses it."""
        try:
            return (float(self.min_velDB.value()), 1.3 * float(self.max_velDB.value()))
        except Exception:
            return None

    def _instantaneous_periods(self, periods, group_vel):
        """Instantaneous period of the CWT at each picked group arrival; the nominal
        period where it cannot be computed (Hilbert path, edges)."""
        T = np.asarray(periods, dtype=float)
        if getattr(self, "cwt_tf", None) is None:
            return T
        out = T.copy()
        for j, (Tj, Uj) in enumerate(zip(T, np.asarray(group_vel, dtype=float))):
            row = int(np.argmin(np.abs(self.cwt_freqs - 1.0 / Tj)))
            fi = dcore.instantaneous_frequency_at(self.cwt_tf[row], self.cwt_freqs[row], self.cwt_t,
                                                  self.dist / Uj)
            # keep the nominal period if the estimate is off by more than 25 % (noise)
            if np.isfinite(fi) and abs(1.0 / fi / Tj - 1.0) < 0.25:
                out[j] = 1.0 / fi
        return out

    def _draw_far_field(self, ax, dist_km):
        """Vertical lines at the longest periods with dist >= 2 and 3 wavelengths
        (reference model). Longer periods: near field, phase constant and CWT near the
        zero lag are unreliable; pick them with care."""
        curves = getattr(self, "all_curves", None)
        if not curves or "fundamental" not in curves:
            return
        T = np.asarray(curves["fundamental"]["period"], dtype=float)
        c = np.asarray(curves["fundamental"]["PHV"], dtype=float)
        okc = np.isfinite(T) & np.isfinite(c)
        T, c = T[okc], c[okc]
        if len(T) < 2:
            return
        for n, ls in ((2.0, "--"), (3.0, ":")):
            tl = dcore.far_field_period(dist_km, T, c, n)
            if np.isfinite(tl):
                ax.axvline(tl, color="magenta", linestyle=ls, linewidth=1.0)
                ax.text(tl, 0.98, " %g\u03bb" % n, color="magenta", fontsize=8,
                        transform=ax.get_xaxis_transform(), va="top")

    def _overlay_saved(self, tr, kind, ax):
        """Draw the curve saved in the project for this pair (dsp or phv), if any."""
        try:
            key = tr.stats.station + "_" + tr.stats.channel + "_" + kind
            rec = self.project.project_dispersion.get(key) if isinstance(
                getattr(self.project, "project_dispersion", None), dict) else None
            if rec and len(rec.get("period", [])):
                ax.plot(rec["period"], rec["velocity"], color="white" if kind == "dsp" else "black",
                        linestyle="--", linewidth=1.2, marker="x", markersize=4, label="saved")
        except Exception:
            pass

    def find_ridges(self, scalogram2, vel, height, distance, num_ridges):

        distance = int(distance)
        dim = scalogram2.shape[1]
        ridges = np.zeros([num_ridges, dim])
        peak = np.zeros([num_ridges, dim])
        group_vel = np.zeros([num_ridges, dim])

        for j in range(dim):

            peaks, properties = find_peaks(scalogram2[:,j], height = height, threshold=-5, distance = distance)
            # strongest maxima first, so that the ridges kept are the strongest ones
            # (find_peaks returns them in velocity order)
            if len(peaks) > 0:
                o = np.argsort(properties['peak_heights'])[::-1]
                peaks = peaks[o]
                properties = {key: np.asarray(val)[o] for key, val in properties.items()}

            for k in range(num_ridges):

                try:
                    if len(peaks)>0:
                        ridges[k, j] = peaks[k]

                        peak[k, j] = properties['peak_heights'][k]
                        group_vel[k,j] = vel[int(peaks[k]),0]
                    else:
                        ridges[k, j] = "NaN"
                        peak[k, j] = "NaN"
                        group_vel[k, j] = "NaN"

                except:

                    ridges[k, j] = "NaN"
                    peak[k, j] = "NaN"
                    group_vel[k, j] = "NaN"


        return ridges, peak, group_vel


    def on_click_matplotlib(self, event, canvas):
        if isinstance(canvas, MatplotlibCanvas):

            x1_value, y1_value = event.xdata, event.ydata

            period, pick_vel, _ = self.find_pos(x1_value, y1_value)
            self.solutions.append(pick_vel)
            self.periods_now.append(period)
            self.canvas_plot1.plot(period, pick_vel, color="purple", axes_index=1, clear_plot=False, marker="." )

    def find_pos(self, x1, y1):

        value_period, idx_periods = self.find_nearest(self.periods, x1)
        dim = self.group_vel.shape[0]
        rms = []

        for k in range(dim):
            group_vel_test = self.group_vel[k, :][idx_periods]
            err = abs(group_vel_test - y1)
            if err > 0:
                rms.append(err)
            else:
                err = 100
                rms.append(err)

        rms = np.array(rms)
        idx = np.argmin(rms)
        return value_period, self.group_vel[idx, idx_periods], idx

    # def key_pressed(self, event):
    #
    #     if event.key == 'r':
    #         x1_value, y1_value = event.xdata, event.ydata
    #         print(x1_value, y1_value)
    #         period, pick_vel,idx = self.find_pos(x1_value, y1_value)
    #         # check if is in solutions
    #         if period in self.periods_now and pick_vel in self.solutions:
    #             self.periods_now.remove(period)
    #             self.solutions.remove(pick_vel)
    #             self.canvas_plot1.plot(period, pick_vel, color=self.colors[idx], axes_index=1, clear_plot=False, marker=".")

    @staticmethod
    def __get_vel_from_selection(data, idx):
        period = []
        vel = []
        for index in idx:
            data_at_idx = data[index,:]
            if isinstance(data_at_idx, float) and isinstance(data_at_idx, float):
                period.append(data_at_idx[0])
                vel.append(data_at_idx[1])

        return period, vel

    def get_def_velocities(self, selector):

        all_data = []  # List to store (period, velocity) tuples
        power = []
        period = []
        vel = []

        if selector == "phase":
            for phase_collection in self.selectors_phase_vel:
                for idx_selected_phase in phase_collection.ind:
                    vel = phase_collection.xys[idx_selected_phase, 1]
                    period = phase_collection.xys[idx_selected_phase, 0]
                    all_data.append((period, vel))

        elif selector == "group":
            for group_collection in self.selectors_group_vel:
                t_nom = getattr(group_collection, "T_nominal", None)
                knd = getattr(group_collection, "kind", "dots")
                for idx_selected_group in group_collection.ind:
                    period = group_collection.xys[idx_selected_group][0]
                    vel = group_collection.xys[idx_selected_group][1]
                    if not (np.isfinite(period) and np.isfinite(vel)):
                        continue
                    tn = float(t_nom[idx_selected_group]) if t_nom is not None else float(period)
                    all_data.append((period, vel, tn, knd))

        # Sort the data based on the period
        if len(all_data) > 0:
            all_data = [d if len(d) == 4 else (d[0], d[1], d[0], "phase") for d in all_data]
            if selector == "group" and len({d[3] for d in all_data}) > 1 and len(all_data) >= 3:
                # picked on both ridge sets: one clean curve (see dcore.merge_ridge_picks)
                Ts = np.array([d[0] for d in all_data], dtype=float)
                bin_dlnT = 0.5 * np.log(self.period_max_cwtDB.value() / self.period_min_cwtDB.value()) \
                    / max(self.atomsSB.value() - 1, 1)
                T_m, U_m, src, k_m = dcore.merge_ridge_picks(Ts, [d[1] for d in all_data],
                                                             [d[3] for d in all_data], bin_dlnT)
                print("Merged pick: %d points from %d selected (%d blended)"
                      % (len(T_m), len(all_data), k_m.count("blend")))
                all_data = [(float(t), float(u), all_data[i][2], k) for t, u, i, k in zip(T_m, U_m, src, k_m)]
            sorted_data = sorted(all_data, key=lambda x: x[0])
            period, vel, t_nominal, kinds = map(list, zip(*sorted_data))
            if selector == "group":
                # nominal CWT period of each pick (row used for the phase and the power)
                self.period_grp_nominal = t_nominal
                self.period_grp_kind = kinds

            for period_test, vel_test, tn_test, _k in zip(period, vel, t_nominal, kinds):
                value, idx_period = self.find_nearest(self.period_single, tn_test)
                value, idx_vel = self.find_nearest(self.vel_single, vel_test)
                power.append(self.scalogram2[idx_vel, idx_period])

        return period, vel, power

