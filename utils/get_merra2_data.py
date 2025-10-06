from typing import Dict, Optional
import requests
import logging
import os
from pathlib import Path
from time import sleep
from numpy import random
from tqdm import tqdm
from contextlib import nullcontext
import xarray as xr

# directory to save output data in. The final directory name is assumed to be the field/
# variable name being downloaded, and it will consequently be inserted into the
# downloaded filenames to ensure unique names
ODIR = Path(__file__).parent.parent.parent / "data/6hrly/UV"
# whether to stop the code upon HTTP/connection errors. Run for at least one file to
# ensure the script is working properly before turning this off
RAISE_ERRORS = False
# number of retry attempts if download is unsuccessful
NRETRIES = 25
# whether to log progress to the screen
VERBOSE = False
# number of processors to use... Note GES DISC will block some if you use too many
NWORKERS = 8
# testing mode if true
TESTING = False
# how many timesteps to coarsen, None for no coarsening
COARSEN: Optional[int] = None
# whether to run in parallel
PARALLEL = True


def parse_atts(url: str) -> Dict[str, str]:
    # break up the URL into a dictionary of query parameters
    return {
        link.split("=")[0]: link.split("=")[1]
        for link in url[url.index("?") + 1 :].split("&")
        if "=" in link
    }


def get_filename(url: str) -> str:
    return (
        os.path.split(url.split("=")[0])[1]
        .split("?")[0]
        .split("%3A")[-1]
        .replace(".nc4.", ".")
        .replace(".dap.", ".")
    )


def get_oname(fname: str, odir: Path = ODIR) -> str:
    fparts = fname.replace("_401.", "_400.").split(".")
    return ".".join(fparts[:2] + [odir.name, fparts[2], "nc"])


def coarsen_file(
    f: Path, ntimes: int, ofreq: Optional[str] = None, enforce_ofreq: bool = True
):
    try:
        with xr.open_dataset(f) as ds:
            cds = ds.coarsen(time=ntimes, coord_func="min").mean(keep_attrs=True)
        infreq = f.parent.parent.name
        if ofreq is None:
            if infreq == "hourly":
                if ntimes < 24:
                    ofreq = f"{ntimes}hrly"
                elif ntimes == 24:
                    ofreq = "daily"
            elif infreq[1:] == "hrly":
                imult = int(infreq[0])
                if imult * ntimes == 24:
                    ofreq = "daily"
                elif imult < 24:
                    ofreq = f"{imult*ntimes}hrly"
            elif infreq == "daily":
                if ntimes == 30:
                    ofreq = "monthly"
                elif ntimes < 30:
                    ofreq = "{ntimes}dly"

        if ofreq is None:
            raise ValueError(
                "no output frequency directory name was given, and one could"
                "not be guessed based on the data. Please specify the output frequency"
                " directory name manually"
            )
        if enforce_ofreq:
            if ofreq[0].isdigit():
                ofreq_code = ofreq[:2]
            else:
                ofreq_code = ofreq[:1]
            if "d" in ofreq_code:
                ofreq_code = ofreq_code.upper()
            new_times = cds.time.values.astype(f"<M8[{ofreq_code}]").astype("<M8[ns]")
            cds = cds.assign_coords(time=new_times)
        outf = f.parent.parent.parent / ofreq / f.parent.name / f.name
        outf.parent.parent.mkdir(exist_ok=True)
        outf.parent.mkdir(exist_ok=True)
        cds.to_netcdf(outf)
    except BaseException as e:
        if any(isinstance(e, cls) for cls in [ValueError, RuntimeError, OSError]):
            return
        else:
            raise e


def fetch_merra_data(
    url: str,
    raise_errors: bool = RAISE_ERRORS,
    odir: Path = ODIR,
    coarsen: Optional[int] = COARSEN,
    ofreq_name: Optional[str] = None,
):
    # download data from a MERRA2 URL

    # get the file name
    try:
        fname = parse_atts(url)["LABEL"]
    except KeyError:
        fname = get_filename(url)
    # insert the field name into the filename
    fname = get_oname(fname, odir)
    # loop until success or max retries
    for _i in range(NRETRIES):
        try:
            result = requests.get(url)
            # make sure the request is valid
            result.raise_for_status()
            # write data
            with open(odir / fname, "wb") as f:
                # optional progress bar if verbose
                pbar = (
                    tqdm(
                        total=int(result.headers.get("content-length")),  # type: ignore
                        unit="B",
                        unit_scale=True,
                        desc=fname,
                        initial=0,
                        ascii=True,
                    )
                    if VERBOSE
                    else nullcontext()
                )
                with pbar:
                    for chunk in result.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            if isinstance(pbar, tqdm):
                                pbar.update(len(chunk))
            if VERBOSE:
                logging.info(fname + " saved!")
        except requests.exceptions.RequestException:
            # sleep then retry
            sleep(random.choice(18) + 3)
            continue
        else:  # break loop if try is successful
            break
    else:  # if loop was not broken, log or raise the error
        if raise_errors:
            result = requests.get(url)
            result.raise_for_status()
        else:
            try:
                result = requests.get(url)
                logging.warning(
                    f"requests.get() returned an error code {result.status_code}"
                )
            except requests.exceptions.RequestException as e:
                logging.warning(f"requests.get() returned an error {e}")
            return
    if coarsen is not None:
        coarsen_file(odir / fname, coarsen, ofreq=ofreq_name)


def test_downloads():
    # first visit the url below and generate links
    # https://disc.gsfc.nasa.gov/datasets/M2T3NPTDT_5.12.4/summary?keywords=M2T3NPTDT
    global VERBOSE, RAISE_ERRORS, NRETRIES
    VERBOSE = True
    RAISE_ERRORS = True
    NRETRIES = 2

    test_dir = Path(os.environ["merra2"]) / "6hrly/tmp"
    test_dir.mkdir(exist_ok=True)
    whole_url = (
        "https://data.gesdisc.earthdata.nasa.gov/data/MERRA2/"
        "M2T3NPTDT.5.12.4/1980/01/MERRA2_100.tavg3_3d_tdt_Np.19800101.nc4"
    )
    dap_url = (
        "https://goldsmr5.gesdisc.eosdis.nasa.gov/opendap/MERRA2/"
        "M2T3NPTDT.5.12.4/1980/01/MERRA2_100.tavg3_3d_tdt_Np.19800101.nc4.nc4"
        "?DTDTMST,time,lev,lat,lon"
    )
    ges_url = (
        "https://goldsmr5.gesdisc.eosdis.nasa.gov/daac-bin/OTF/"
        "HTTP_services.cgi?FILENAME=%2Fdata%2FMERRA2%2FM2T3NPTDT.5.12.4%2F"
        "1980%2F01%2FMERRA2_100.tavg3_3d_tdt_Np.19800101.nc4&SHORTNAME=M2T3NPTDT"
        "&VARIABLES=DTDTMST&LAYERS=LAYER_1%2C2%2C3%2C4%2C5%2C6%2C7%2C8%2C9%2C10%2C11"
        "%2C12%2C13%2C14%2C15%2C16%2C17%2C18%2C19%2C20%2C21%2C22%2C23%2C24%2C25%2C26"
        "%2C27%2C28%2C29%2C30&BBOX=-90%2C-180%2C90%2C180&DATASET_VERSION=5.12.4"
        "&LABEL=MERRA2_100.tavg3_3d_tdt_Np.19800101.SUB.nc&FORMAT=bmM0Lw"
        "&SERVICE=L34RS_MERRA2&VERSION=1.02"
    )
    ges_fname = parse_atts(ges_url)["LABEL"]
    dap_fname = get_filename(dap_url)
    whole_fname = get_filename(whole_url)
    print("ges:", ges_fname)
    print("dap:", dap_fname)
    print("whole:", whole_fname)
    oname = get_oname(ges_fname, test_dir)
    print(oname)
    print(get_oname(dap_fname, test_dir))
    print(get_oname(whole_fname, test_dir))
    fetch_merra_data(ges_url, odir=test_dir)
    ofile = test_dir / oname
    if ofile.exists():
        ofile.unlink()
    if not any(test_dir.iterdir()):
        test_dir.rmdir()


if __name__ == "__main__":
    from multiprocessing.dummy import Pool

    if TESTING:
        test_downloads()
    else:
        ODIR.stat()
        # name of url file
        urlfile = ODIR / "bad_dtdt_urls.txt"
        urlfile.stat()

        logging.basicConfig(level=logging.INFO)
        # open URL list
        with open(urlfile, "r") as f:
            URL_list = f.read().splitlines()

        # get list of files remaining
        donefiles = set([df.name for df in ODIR.glob("M*.nc")])
        try:  # this naming convention should work for ges-disc subset files
            out_dict = {get_oname(parse_atts(url)["LABEL"]): url for url in URL_list}
        except KeyError:  # but here's a fallback
            out_dict = {get_oname(get_filename(url)): url for url in URL_list}
        allfiles = set([url for url in out_dict])
        leftfiles = allfiles - donefiles
        URL_list = sorted([out_dict[lf] for lf in leftfiles])

        # parallel download
        if PARALLEL:
            nchunks = max(len(URL_list) // NWORKERS // 20, 1)
            with Pool(NWORKERS) as pool:
                list(
                    tqdm(
                        pool.imap_unordered(fetch_merra_data, URL_list, nchunks),
                        total=len(URL_list),
                        ascii=True,
                    )
                )
        else:
            for url in URL_list[:3]:
                fetch_merra_data(url)
