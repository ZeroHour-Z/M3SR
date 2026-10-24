
from pytorch_lightning.utilities.cli import LightningCLI
from src.training.module import RecModel
from src.data.module import RecDataModule


def cli_main():
    LightningCLI(RecModel, RecDataModule, save_config_overwrite=True)

if __name__ == '__main__':
    cli_main()
