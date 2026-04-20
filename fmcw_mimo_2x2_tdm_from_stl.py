from fmcw_mimo_tdm_from_stl import main


if __name__ == "__main__":
    main(
        default_tx_count=2,
        default_rx_count=2,
        default_suffix="mimo_2x2_tdm",
        description="Create a 2x2 TDM FMCW MIMO-ISAR baseline directly from an STL file.",
        fixed_counts=True,
    )