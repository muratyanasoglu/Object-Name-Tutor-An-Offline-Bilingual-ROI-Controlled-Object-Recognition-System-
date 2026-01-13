"""
Plugin System Module
Extensible plugin architecture for custom detectors, exporters, and UI extensions.
"""

import importlib
import inspect
from typing import Dict, List, Optional, Callable, Any
from pathlib import Path
import json


class Plugin:
    """Base plugin class."""
    
    def __init__(self, name: str, version: str = "1.0.0"):
        self.name = name
        self.version = version
        self.enabled = True
    
    def initialize(self):
        """Initialize plugin."""
        pass
    
    def cleanup(self):
        """Cleanup plugin resources."""
        pass


class DetectorPlugin(Plugin):
    """Plugin for custom detectors."""
    
    def detect(self, img: Any) -> List[Dict]:
        """
        Detect objects in image.
        
        Returns:
            List of detection dictionaries with keys: bbox, cls_en, cls_tr, score
        """
        raise NotImplementedError


class ExporterPlugin(Plugin):
    """Plugin for custom exporters."""
    
    def export(self, data: Any, output_path: str, **kwargs) -> bool:
        """
        Export data to file.
        
        Args:
            data: Data to export
            output_path: Output file path
            **kwargs: Additional export options
            
        Returns:
            True if successful
        """
        raise NotImplementedError


class UIPlugin(Plugin):
    """Plugin for UI extensions."""
    
    def get_menu_items(self) -> List[Dict]:
        """
        Get menu items to add to UI.
        
        Returns:
            List of menu item dictionaries with keys: name, action (callable)
        """
        return []
    
    def get_toolbar_items(self) -> List[Dict]:
        """
        Get toolbar items to add to UI.
        
        Returns:
            List of toolbar item dictionaries with keys: name, icon, action (callable)
        """
        return []


class PluginManager:
    """Manages plugins."""
    
    def __init__(self, plugin_dir: Optional[str] = None):
        """
        Initialize plugin manager.
        
        Args:
            plugin_dir: Directory to load plugins from
        """
        self.plugin_dir = plugin_dir or "plugins"
        self.plugins: Dict[str, Plugin] = {}
        self.detector_plugins: List[DetectorPlugin] = []
        self.exporter_plugins: List[ExporterPlugin] = []
        self.ui_plugins: List[UIPlugin] = []
    
    def load_plugin(self, plugin_path: str) -> bool:
        """
        Load a plugin from file.
        
        Args:
            plugin_path: Path to plugin file
            
        Returns:
            True if loaded successfully
        """
        try:
            spec = importlib.util.spec_from_file_location("plugin", plugin_path)
            if spec is None or spec.loader is None:
                return False
            
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            # Find plugin class
            for name, obj in inspect.getmembers(module):
                if (inspect.isclass(obj) and 
                    issubclass(obj, Plugin) and 
                    obj != Plugin and
                    obj != DetectorPlugin and
                    obj != ExporterPlugin and
                    obj != UIPlugin):
                    
                    plugin = obj()
                    plugin.initialize()
                    
                    self.plugins[plugin.name] = plugin
                    
                    # Categorize plugin
                    if isinstance(plugin, DetectorPlugin):
                        self.detector_plugins.append(plugin)
                    elif isinstance(plugin, ExporterPlugin):
                        self.exporter_plugins.append(plugin)
                    elif isinstance(plugin, UIPlugin):
                        self.ui_plugins.append(plugin)
                    
                    return True
            
            return False
        except Exception as e:
            print(f"Error loading plugin {plugin_path}: {e}")
            return False
    
    def load_plugins_from_directory(self, directory: Optional[str] = None):
        """Load all plugins from a directory."""
        if directory is None:
            directory = self.plugin_dir
        
        plugin_dir = Path(directory)
        if not plugin_dir.exists():
            plugin_dir.mkdir(parents=True, exist_ok=True)
            return
        
        for plugin_file in plugin_dir.glob("*.py"):
            if plugin_file.name != "__init__.py":
                self.load_plugin(str(plugin_file))
    
    def get_detector_plugins(self) -> List[DetectorPlugin]:
        """Get all detector plugins."""
        return [p for p in self.detector_plugins if p.enabled]
    
    def get_exporter_plugins(self) -> List[ExporterPlugin]:
        """Get all exporter plugins."""
        return [p for p in self.exporter_plugins if p.enabled]
    
    def get_ui_plugins(self) -> List[UIPlugin]:
        """Get all UI plugins."""
        return [p for p in self.ui_plugins if p.enabled]
    
    def enable_plugin(self, plugin_name: str):
        """Enable a plugin."""
        if plugin_name in self.plugins:
            self.plugins[plugin_name].enabled = True
    
    def disable_plugin(self, plugin_name: str):
        """Disable a plugin."""
        if plugin_name in self.plugins:
            self.plugins[plugin_name].enabled = False
    
    def unload_plugin(self, plugin_name: str):
        """Unload a plugin."""
        if plugin_name in self.plugins:
            plugin = self.plugins[plugin_name]
            plugin.cleanup()
            
            if isinstance(plugin, DetectorPlugin):
                self.detector_plugins.remove(plugin)
            elif isinstance(plugin, ExporterPlugin):
                self.exporter_plugins.remove(plugin)
            elif isinstance(plugin, UIPlugin):
                self.ui_plugins.remove(plugin)
            
            del self.plugins[plugin_name]
    
    def cleanup_all(self):
        """Cleanup all plugins."""
        for plugin in list(self.plugins.values()):
            plugin.cleanup()
        self.plugins.clear()
        self.detector_plugins.clear()
        self.exporter_plugins.clear()
        self.ui_plugins.clear()



