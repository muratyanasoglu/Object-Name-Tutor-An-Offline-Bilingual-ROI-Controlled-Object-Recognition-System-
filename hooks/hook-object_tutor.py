from PyInstaller.utils.hooks import collect_submodules, collect_data_files

hiddenimports = collect_submodules('object_tutor')
datas = collect_data_files('object_tutor')