import yaml
def config():
    with open("config.yaml",mode="r") as file:
        return yaml.safe_load(file)