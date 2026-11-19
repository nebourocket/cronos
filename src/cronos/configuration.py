"""Configuration module for the cronos library.

Provides the Configuration class for managing application settings,
configuration loading from various sources, and environment variable
handling.
"""


class Configuration:
    """Configuration class for the cronos library.

    Handles application settings, configuration loading from files,
    and environment variable management.
    """

    def __init__(self, config_path: str | None = None, env_prefix: str | None = None):
        """Initialize the Configuration instance.

        Args:
            config_path: Path to configuration file (YAML or JSON).
            env_prefix: Prefix for environment variable lookup.
        """
        self._config = {}
        self._env_prefix = env_prefix or "CRONOS"
        self._config_path = config_path

        if config_path:
            self.load_from_file(config_path)

    def load_from_file(self, path: str) -> None:
        """Load configuration from a YAML or JSON file.

        Args:
            path: Path to the configuration file.

        Raises:
            FileNotFoundError: If the config file does not exist.
            ValueError: If the file format is unsupported.
        """
        import json
        import os

        if not os.path.exists(path):
            raise FileNotFoundError(f"Configuration file not found: {path}")

        _, ext = os.path.splitext(path)
        ext = ext.lower()

        with open(path, "r", encoding="utf-8") as f:
            if ext in (".yaml", ".yml"):
                try:
                    import yaml
                    self._config = yaml.safe_load(f) or {}
                except ImportError:
                    raise ValueError("YAML support requires PyYAML. Install with: pip install pyyaml")
            elif ext == ".json":
                self._config = json.load(f)
            else:
                raise ValueError(f"Unsupported config file format: {ext}")

    def get(self, key: str, default: object | None = None) -> object | None:
        """Get a configuration value by key.

        Supports nested keys using dot notation (e.g. "database.host").

        Args:
            key: Configuration key, supports dot notation for nested values.
            default: Default value if key is not found.

        Returns:
            The configuration value or default.
        """
        keys = key.split(".")
        value = self._config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    def get_env(self, key: str, default: object | None = None) -> object | None:
        """Get a configuration value from an environment variable.

        The environment variable name is constructed as:
        {env_prefix}_{key.upper()}

        Args:
            key: Configuration key (will be uppercased for env lookup).
            default: Default value if the environment variable is not set.

        Returns:
            The environment variable value or default.
        """
        import os

        env_name = f"{self._env_prefix}_{key.upper()}"
        return os.environ.get(env_name, default)

    def set(self, key: str, value: object) -> None:
        """Set a configuration value.

        Supports nested keys using dot notation.

        Args:
            key: Configuration key, supports dot notation for nested values.
            value: Value to set.
        """
        keys = key.split(".")
        config = self._config

        # Navigate/create nested dicts
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def reload(self) -> None:
        """Reload configuration from the original config file path."""
        if self._config_path:
            self.load_from_file(self._config_path)

    @property
    def config(self) -> dict:
        """Return the full configuration dictionary.

        Returns:
            Dictionary containing all configuration values.
        """
        return self._config

    def __contains__(self, key: str) -> bool:
        """Check if a key exists in the configuration.

        Args:
            key: Configuration key to check.

        Returns:
            True if the key exists, False otherwise.
        """
        return self.get(key) is not None or key in self._config

    def __getitem__(self, key: str) -> object:
        """Allow dictionary-style access via config[key].

        Args:
            key: Configuration key.

        Returns:
            The configuration value.
        """
        return self.get(key)

    def __setitem__(self, key: str, value: object) -> None:
        """Allow dictionary-style assignment via config[key] = value.

        Args:
            key: Configuration key.
            value: Value to set.
        """
        self.set(key, value)

    def __repr__(self) -> str:
        """Return a string representation of the configuration.

        Returns:
            String representation showing the config path and key entries.
        """
        return f"Configuration(config_path={self._config_path!r}, keys={list(self._config.keys())[:5]!r}...)"


# Default configuration instance
_default_config: Configuration | None = None


def get_default_config() -> Configuration:
    """Get or create the default Configuration instance.

    Returns:
        The default Configuration instance.
    """
    global _default_config
    if _default_config is None:
        _default_config = Configuration()
    return _default_config


def set_default_config(config: Configuration) -> None:
    """Set the default Configuration instance.

    Args:
        config: The Configuration instance to set as default.
    """
    global _default_config
    _default_config = config