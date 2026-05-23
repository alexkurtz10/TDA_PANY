# Stuff to use if you want to clean some data:


# this function checks if data is clean, and prints True if so, False if not, and what the issues are
def check_clean(file_path):
    import geopandas
    import maup
    data = geopandas.read_file(file_path)
    print(maup.doctor(data))

# This is a function that cleans whatever shapefile you give it, given the path to that the .shp file in that file, the
# path to the new cleaned .shp file you want, and the epsg code for the area that the data in your shapefile is from. It
# is assumed that one code works.
def clean_shapefile(file_path, cleaned_file_path, epsg_code=26918):    # default epsg code is 26918, for northeast US
    import maup
    import geopandas as gpd

    data = gpd.read_file(file_path)  # convert this data into a GeoDataFrame
    data = data.to_crs(epsg=epsg_code)  # convert the coordinates for this shapefile from lat/long (or whatever else) to a projection, which is better for calculating area
    # with maup.progress():  # gives us a loading bar
    #     data = maup.smart_repair(data, snapped=True, fill_gaps=True)  # fixes overlaps and gaps. also raises a shitton of future warnings. you can ignore them
    print(maup.doctor(data))  # print the remaining issues with the shapefile. If we get True, there are no issues

    data.to_file(cleaned_file_path)                                          # moves our new data to the new shapefile

check_clean("./Data/NY/NY.shp")
# clean_shapefile("./Data/NY/NY.shp","./Data/NY/NY_cleaned.shp")
