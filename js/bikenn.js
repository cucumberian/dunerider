// Small neural-network behaviour model of the motocross bike.
//
// A compact MLP (28 features -> 48 tanh -> 10 outputs) trained offline on
// ~38k transitions recorded from the REAL Bike physics. It predicts where the
// bike will be ~0.25 s later from its current state:
//   inputs : speed, radial velocity, clearance over the sand, wheel contacts,
//            pitch/roll rates, slopes, sink, controls, and the terrain
//            profile 8/20/40 m ahead + sideways.
//   outputs: speed, radial velocity, clearance, pitch, pitchRate, yawRate,
//            airborne flag, crashed flag, side-slip velocity, future ground
//            slope along the heading.
// The real physics stays authoritative; this is a behaviour/forecast model
// (and can drive the bike through a tiny model-predictive controller).
class BikeNN {
    static H = 0.25;              // prediction horizon, seconds
    static NIN = 28;
    static NHID = 48;
    static NOUT = 10;
    static OUT_SCALE = [50, 10, 8, 1.5, 5, 2, 1, 1, 15, 1];

    // weights are filled by tools/train_bikenn.py (JSON embedded below)
    static WEIGHTS = {
        inScale: [4.80678,2.21106,4.77907,11.48533,2.66026,1.06113,1.06918,1.52764,2.62734,9.54974,0.88139,3.60797,2.94361,3.82719,2.21819,3.87763,3.12696,1.85419,3.18398,3.15287,5.51222,2.0767,2.56116,1.92501,2.15263,1.44464,0.68368,3.75494],
        inBias: [-1.38415,-0.06889,-1.29525,0.12485,-0.46504,0.35793,0.38115,-0.06932,-0.00406,0.00761,-0.01488,-0.09851,-0.02555,-0.68642,-1.53422,-0.3526,-0.00432,-0.02199,-0.3507,-2.52045,-0.18567,-0.75144,-0.00258,0.00832,0.02587,5e-05,0.0713,-0.28612],
        W1: [-0.0716,0.176,0.1386,0.0095,1.3489,-0.0014,-0.6268,3.4603,1.6207,-0.0786,0.0195,0.0249,0.0872,-0.6985,-0.2388,-0.1364,0.0755,0.2009,0.1344,0.0368,-0.8532,-0.2192,-0.925,-0.0595,0.0843,-0.0313,0.0151,0.1862,0.4976,-0.9415,-0.0285,-0.0548,-1.7251,1.4258,-0.0234,0.1989,0.1329,-0.1032,0.0095,0.1286,0.1881,-0.132,0.1274,0.1435,0.0353,-0.298,-0.0755,-0.1899,0.4272,0.0889,1.5521,-0.2134,0.2455,-0.2605,-0.2762,-0.0604,-0.1852,0.0024,-1.3331,0.4779,-1.2184,0.5187,0.4974,-0.5279,1.0401,-0.1884,-0.0225,-0.1005,0.0475,2.1094,-0.0633,-0.1285,-0.3349,-0.0251,-0.1051,-0.5635,0.335,0.158,-0.4951,-0.0723,-0.1936,-0.3756,-0.447,0.24,0.4752,-1.2245,-0.3497,0.0585,-0.8828,-0.0545,0.2779,-0.4967,-0.5403,-0.0849,-0.0231,0.0119,-0.0376,-0.2332,0.0413,-0.0387,-0.0019,-0.065,-0.0352,-0.5409,0.0098,0.1624,0.0897,0.0315,0.0464,-0.1986,0.5884,-0.039,-0.0633,-0.292,-0.9525,-0.0453,-1.3218,0.2228,0.2629,0.0659,0.0742,0.0886,0.1495,0.0798,0.0502,-1.1827,-0.1527,-0.0872,-0.2196,-0.11,-0.005,0.3081,1.1605,0.266,0.3829,0.1239,0.0699,0.1698,-0.8223,-0.3432,-0.3105,0.5407,-0.4369,0.2155,3.7402,0.6831,-0.1001,0.6192,-0.3385,-0.0184,-0.0257,-0.292,-0.0157,0.5022,-0.5585,0.0486,0.6333,-0.6296,0.2778,-0.1649,0.2461,0.1007,0.1077,-0.1009,0.0456,-0.2848,0.3449,-0.9845,-0.3469,-0.6927,0.8822,-0.1685,-1.5756,0.0297,-0.2513,2.6484,1.5468,-0.2085,0.5232,-0.3346,-0.0707,-0.3795,0.1754,0.377,-0.0012,0.4798,0.2189,0.4132,0.1047,-0.24,0.6526,0.5332,-0.1693,0.0876,-0.3352,0.0101,0.195,0.0647,-0.1494,0.1456,0.8782,1.438,1.4088,-0.0007,-0.0699,0.0877,-0.0691,0.0415,-0.0422,0.4603,0.0325,0.0649,-0.0003,-0.0104,0.0338,-0.025,-0.0049,1.0504,-0.1871,0.1489,-0.0412,0.0444,5.5012,-1.0297,0.6044,-0.3844,0.4167,0.4493,2.4993,0.8119,0.7515,0.817,-0.1767,-0.5337,-0.104,0.0485,-0.0832,-0.3885,0.1372,-0.171,-0.0535,-0.115,0.736,0.3009,-0.5858,0.0715,0.3996,-0.0473,0.1968,0.5519,-0.0531,0.3418,-0.4982,0.3905,0.6669,0.0918,1.7736,0.34,-0.1885,-3.2218,-1.5151,-0.0657,0.09,0.1535,0.2119,-1.0807,0.0585,-0.0032,0.0333,-0.1135,-0.008,0.067,0.5993,-0.2414,0.8903,-0.1188,0.0592,0.287,-0.1723,-0.0422,1.1609,-0.2747,0.3944,0.2,-1.1645,-0.4139,0.1043,-0.034,-0.0099,-0.368,0.1144,0.0797,-0.2211,-0.1329,0.0839,0.1954,0.0567,-0.1263,0.0276,0.1706,-0.511,-0.009,-0.624,0.0853,-0.0234,-0.0804,-0.0162,0.0161,0.8531,-0.0573,-0.2368,0.2457,-1.9182,-0.0536,-0.1297,0.4076,0.4092,0.1331,0.2644,-0.0328,0.0977,1.0066,-0.1225,-0.3718,0.0524,-0.6755,-0.2085,0.0613,1.3205,0.3882,0.0858,0.1235,-0.3008,0.0949,-0.7267,-0.0123,-0.4795,0.0872,0.1222,0.2427,2.9597,-0.4902,-0.4791,0.2784,0.5686,-0.072,-0.3937,0.0702,-0.3755,0.0829,0.0477,-0.1557,-0.1184,-0.3118,-0.1957,-0.3184,-0.346,0.7028,-0.4142,0.1094,-0.1197,0.3611,-0.138,-0.5209,0.2284,-0.3504,-0.0102,0.1821,-0.3946,-0.1273,0.0491,0.2181,-0.1873,0.0216,0.9779,0.1864,-0.3757,-0.3783,-0.3629,-1.2083,0.2273,0.4956,0.048,-0.5483,-0.7592,-0.5005,0.9972,-0.0877,0.2868,0.2651,-0.0697,-0.0814,0.0024,0.156,-0.0902,0.0016,0.5484,0.7551,0.8553,0.7372,-0.152,0.0781,-0.0252,-0.081,-0.0575,0.095,0.0384,0.1157,-0.0137,-0.045,-0.0003,-0.1714,-0.0367,0.167,-0.4279,0.0096,0.0557,0.0935,1.393,-0.1609,-0.6981,-1.2048,-0.1695,-0.6968,-0.7318,0.3791,0.0514,1.3462,0.4137,0.5917,0.0191,-0.3463,0.7551,0.3738,0.0945,0.1909,0.5682,0.2455,0.5439,-0.1938,0.0973,0.1161,0.0801,0.2796,-0.121,0.3063,-0.0157,-0.0437,-0.3392,-0.3356,-0.6706,0.1058,0.2776,-0.2315,-0.1055,-3.04,-1.2925,0.0613,0.2199,-0.2631,0.2212,0.1033,0.4058,0.395,-0.0087,0.0642,0.3695,-0.1466,-2.3014,-0.3551,0.7417,0.5882,-0.5958,0.1625,0.0358,-0.2504,0.2473,0.5364,-0.3642,0.0266,-0.6899,-0.3541,-0.2536,-0.504,-0.4164,0.0947,0.0091,0.1954,0.0497,-0.194,0.1504,0.0885,-0.0727,-0.3907,-0.062,0.4109,-0.7148,0.9906,-0.0364,0.1313,-0.1265,-0.0353,-0.0771,-0.3944,-0.2135,0.0912,0.8693,-0.1772,0.4051,0.7749,0.8824,-0.9516,-0.7229,0.0383,-0.0168,-0.2903,0.072,0.1829,-0.2556,-0.1802,-0.2041,0.1697,0.1198,-0.1607,-0.5793,0.4808,-1.1343,-0.3272,0.2296,0.0724,-0.0605,-0.5088,0.533,1.0554,0.8581,-0.0532,2.3751,-0.6829,-0.602,0.4023,0.3583,-0.4739,0.0193,1.0254,0.1888,0.3594,0.0047,0.5849,-0.1236,-0.12,-0.2058,-0.5032,-0.2576,0.3645,0.0603,0.957,-0.7014,0.0977,0.3159,0.0339,-0.4585,-1.0175,-0.6568,-0.003,-0.5442,0.3127,-0.1334,-0.0812,-0.4502,-0.1189,-0.108,0.052,-0.2539,-0.4499,-0.0962,0.4921,-0.1565,0.242,-0.0516,0.0073,0.0275,-0.038,-1.1211,0.1231,0.0539,-0.267,-0.5691,0.2053,-0.0073,0.2176,0.0709,-0.0037,0.2896,0.0158,0.0243,-0.0189,-0.0605,0.0095,0.0048,0.0113,-0.0318,0.0495,0.001,-0.0129,-0.0054,-0.0674,-0.0051,0.0012,0.0329,-0.0046,-0.0759,-0.006,-0.0261,-0.0191,0.007,0.0547,-0.912,1.3303,-0.0079,0.21,0.5807,-0.9544,0.1338,-0.2418,0.0832,-0.0546,-0.1967,-0.3144,0.0443,0.5655,-0.0219,-0.0863,-0.0611,0.0863,-0.0063,-0.34,0.228,0.0214,0.267,0.2246,-0.2543,0.3408,-0.6198,-0.034,-0.0551,0.3949,0.7497,0.0119,2.0303,0.306,-0.1424,-0.0438,0.417,0.2329,-0.0874,-0.0276,-0.2199,-0.3413,0.0656,0.2603,0.1085,0.036,-0.0653,0.403,-0.8613,0.6078,-1.1389,-0.3701,-0.2228,-0.5022,0.378,-0.0856,0.497,0.0059,-0.2978,-0.1575,-3.604,0.7944,0.7551,-0.4416,-0.2146,-0.0103,0.2226,0.0066,0.2218,-1.1602,0.0824,0.1686,0.1688,0.2147,0.0413,0.1462,0.0094,0.0586,-0.1701,0.1918,-0.1425,0.2403,-1.2193,0.0205,0.1704,1.8607,0.2269,0.0494,2.312,-0.5079,0.7316,-0.243,0.3128,0.0524,0.018,0.2223,0.0219,0.8434,0.2852,0.1722,-0.1538,-0.3347,0.0107,0.2251,-1.2796,-0.6083,-0.2025,-0.1833,0.2248,-0.0568,-0.0101,0.1848,0.1219,0.2929,-0.3408,0.7211,1.1784,0.6156,1.0271,1.1923,0.5671,0.236,0.0066,0.0958,0.1681,0.752,0.6549,0.21,-0.4557,0.4873,0.677,0.0765,-0.4657,-0.1686,0.3115,-0.0597,-0.6329,-0.1959,0.2689,1.4803,1.2953,-0.1311,-0.2453,-0.251,-1.2348,0.3901,0.8914,-0.092,-0.3787,-0.2401,-0.1165,0.2174,-0.382,0.0515,-0.0602,0.0348,-0.6698,0.1961,-0.0578,1.1382,-0.3746,0.2134,0.4814,-0.7378,0.0862,1.0211,-0.2859,-0.3556,-0.2313,-1.1234,-0.0905,0.2514,-0.6736,0.0473,0.1431,0.087,-0.996,-0.3483,0.9129,-0.5084,0.4492,0.1531,0.3771,0.4563,-0.1288,-0.8285,0.1252,0.3245,-0.5117,-0.6277,-1.0548,0.6075,-0.137,0.0413,-0.2411,0.0751,-0.1684,-0.0177,0.1427,0.1104,2.2633,-0.121,-1.0064,-0.275,-0.4697,-0.1877,1.114,-0.2489,0.0119,-0.0669,0.4074,-0.0205,-0.2246,-0.6823,-0.1375,-0.0993,-0.6425,-0.3105,-0.9978,-0.371,-0.0859,-0.479,0.6228,-0.4729,-0.0612,-0.6877,0.7651,0.3435,0.5393,-0.7148,-1.3408,0.5414,-1.5632,0.5627,-0.4997,-0.3655,0.0211,-0.2444,-0.2593,-0.1662,-0.0982,0.357,0.0907,-0.5099,0.5881,0.2211,0.6525,0.1409,0.0803,0.17,-0.4239,0.2544,0.2881,0.7162,0.0025,-0.1501,3.3808,-1.2774,-1.1057,-0.1915,-0.1049,0.0853,0.0202,0.3497,0.1479,1.4953,0.1171,0.2279,0.0997,-0.0286,-0.074,0.1703,-0.0088,0.1281,-1.3639,0.2876,-0.1277,-0.8948,0.0107,-0.007,-0.405,0.9262,0.1463,-0.9224,-0.6326,-0.1509,-0.7462,2.779,1.2255,-0.4069,0.2014,-0.0014,-0.4902,-0.0936,-0.0735,-2.04,0.2128,0.1349,0.1742,-0.6895,-0.8919,0.5361,0.1893,-0.1731,-0.2331,-0.156,0.3283,0.2385,0.5933,0.2523,-0.266,-0.2532,-0.939,0.0116,-0.4215,-0.1531,-0.3541,-0.0811,-0.5362,0.0336,0.2176,0.1264,0.1414,-0.0423,0.5225,0.0586,-0.1313,-0.3477,-0.5278,-0.237,-0.6221,-0.2653,0.3985,-0.339,-0.3625,-0.219,0.0276,-0.0029,0.2855,0.3564,-0.3316,-0.2775,-0.2627,1.0531,-0.7469,-0.36,-0.7244,0.6202,-0.2756,-0.8096,0.0798,0.5517,-0.4081,-0.3308,-0.1595,-0.4093,0.477,-0.3849,0.7055,-0.2909,0.2422,0.0599,0.2234,-0.259,0.074,0.044,-0.0309,-0.0,-0.0114,0.3989,0.4552,-0.1575,-0.2708,0.0325,0.0106,-0.0054,0.0072,0.1913,0.0056,0.0207,-0.0011,-0.0002,0.0278,0.0396,0.0458,-0.1286,0.0316,-0.0267,0.0076,0.0006,0.1119,0.0712,-0.1517,-0.6684,0.1212,-0.007,1.1157,-0.6356,-0.1617,0.5736,0.4117,-0.1265,-0.0843,-0.3461,-1.0541,-0.5357,1.0075,0.414,-0.3996,-0.0282,0.4654,0.5969,-0.2623,-0.1848,1.0279,-0.0614,-0.3739,-0.0532,0.8475,-0.1215,-0.683,-0.3442,-0.2976,-0.1536,1.3592,-0.1665,-0.7533,0.6864,-0.0879,0.461,-0.3848,0.3769,0.0778,0.4698,0.2502,-0.1391,0.1477,-0.1022,0.2275,0.2927,-1.8696,0.2955,-0.4931,-0.1964,-0.3694,-1.177,0.0066,0.056,0.051,0.5479,-0.6244,0.1073,-0.278,-0.2299,-0.3633,0.0328,0.1074,0.1041,-0.0368,-0.1748,0.0862,-0.0248,-0.0903,0.0018,0.0341,0.2503,0.0407,-0.0913,-1.0747,0.222,0.235,0.0711,-0.0473,0.0653,0.0242,-0.1663,-0.5006,0.9793,-0.0704,-0.1684,-0.4936,0.2794,-0.4141,0.4301,-0.4783,0.0718,-0.9589,-0.1676,-0.0743,0.1593,0.0324,-0.4037,0.2486,0.4483,0.1953,0.3151,1.263,0.3788,-0.0903,-0.4109,-0.2213,-0.8023,0.6939,0.4863,0.0795,-0.7341,0.1433,0.3061,-4.3116,0.9306,1.0496,-0.1814,0.1353,0.3899,0.0469,0.0926,0.3293,0.8078,0.0657,0.0941,-0.1316,-0.1162,-0.3847,-0.4933,0.099,-0.1934,0.8011,-0.4688,0.1553,0.0013,0.1828,-1.401,-0.2151,-0.2276,-0.288,-0.0921,-1.0831,0.1341,-0.0241,2.9748,1.1211,0.4501,-0.3563,0.1696,0.4305,-0.0124,0.2967,-0.1471,-0.0632,-0.2417,-2.4054,0.2743,-1.4072,-0.5108,1.3411,-0.2874,-0.0661,0.0319,0.1565,-0.2073,-0.1232,-0.2006,0.9768,0.0328,2.2584,-0.1916,-0.3074,0.0659,-0.0107,-0.0617,-0.0728,0.0126,0.1203,-0.304,0.1498,-0.0304,-0.0355,0.1523,-0.3319,0.2124,0.3842,0.5474,0.6214,0.0903,0.0514,0.1906,0.1723,-1.1444,-1.0697,0.8878,-0.0152,-0.073,3.3089,-0.168,-0.9374,2.1503,0.4507,-0.3388,0.1,0.0699,-0.3345,-0.6184,0.0026,-0.2254,0.0524,-0.2326,-0.026,-0.7539,0.7758,-0.1819,-0.0658,-0.1131,0.3145,-0.0507,-0.0894,1.7181,-0.046,-0.1483,0.2495,0.0335,-3.1399,0.8287,-0.3551,-3.6191,-1.1676,0.2358,-0.6306,0.2804,-0.2023,-0.934,-0.3843,0.127,-0.0582,-0.327,0.2814,-0.089,-0.6594,0.0242,-0.394,-0.7573,0.1946,0.0984,-0.2585,0.1324,-0.5209,0.6239,0.1149,-0.1224,0.075,-0.2186,0.4666,-0.635,0.9471,0.5007,0.2059,-0.4947,-0.7311,-0.315,0.1366,-0.0104,-0.7126,-0.0697,-0.5641,-0.3166,-0.2118,0.6017,-0.0646,0.5065,-0.2589,-0.5417,0.1376,-0.1557,0.4193,-0.5208,0.5293,-0.7905,1.1476,-0.0789,0.8951,-0.0492,-0.0934,-0.3249,-0.4837,-0.2225,0.5209,0.1568,0.1001,0.2351,-0.0117,-0.6464,0.1345,-0.3048,0.0752,0.6734,0.2784,0.2204,0.4379,-0.4176,-0.7948,-0.1738,0.8482,-0.5333,0.2997,0.3911,-0.3556,0.0106,-0.7508,0.207,0.2103,0.3425,-0.411,-0.0861,0.6979,0.0155,0.152,-0.0532,-0.2131,0.1157,-0.4342,0.2368,1.7852,0.0656,1.1767,0.0851,-0.3922,0.8126,0.0003,-0.0886],
        b1: [1.051,-0.9103,-0.8623,1.378,-0.9655,-0.3049,0.9118,-0.9445,0.526,1.0973,1.6749,-0.0118,-0.4302,1.4568,0.1929,0.3595,1.564,0.7325,-0.6045,0.4278,0.6268,-1.1738,-0.6395,-1.4694,-0.5771,1.2211,0.6271,-0.2615,0.5604,-0.1244,0.6679,0.4944,0.4537,0.9834,-0.4894,0.9026,-0.4335,0.5167,0.7908,-1.184,-0.471,1.3645,-0.6787,-0.5056,1.1699,0.4721,0.2517,-1.526],
        W2: [0.0079,0.0069,-0.0325,-0.0207,-0.0553,-0.0189,0.0266,-0.0092,0.0265,-0.0033,0.0643,0.0214,-0.0147,0.0356,0.012,-0.0074,-0.0173,-0.0239,0.0246,0.029,-0.0448,0.1566,-0.0268,0.0176,0.0066,-0.0023,0.0023,0.011,-0.012,-0.0125,0.0207,0.026,0.0009,0.03,-0.0145,0.0093,0.0072,-0.0104,-0.0323,-0.0122,0.0231,-0.0142,0.0206,-0.015,0.0373,0.019,0.0283,0.0324,-0.0223,0.084,-0.0068,-0.1477,0.0858,-0.0028,-0.0057,-0.0911,-0.0212,0.0106,0.1155,0.0601,-0.0782,-0.0125,0.0656,-0.0552,-0.065,0.0409,-0.0483,-0.0017,-0.0699,0.797,0.0499,-0.0005,0.0636,0.0656,-0.0271,0.0309,-0.0335,-0.0226,-0.0263,-0.0383,0.046,0.0433,0.006,0.3066,-0.0142,-0.0995,0.3494,0.0807,-0.0057,-0.0186,-0.0193,0.0852,0.0126,0.026,-0.0063,0.0056,0.0196,-0.0261,-0.0148,0.0183,-0.0393,0.0055,-0.0062,-0.0089,0.0099,0.0308,-0.091,-0.0677,0.0013,-0.0065,0.0707,-0.0089,0.0254,-0.0651,0.0057,0.0024,-0.0044,1.1169,-0.0007,0.0279,-0.0107,0.0236,0.0122,-0.0085,-0.0012,0.015,0.0135,-0.0019,-0.0145,-0.0363,-0.0205,-0.2859,-0.0023,0.0439,-0.068,-0.0363,0.0043,0.0114,0.0445,-0.0146,-0.0226,-0.0253,0.0087,-0.0297,-0.0104,-0.0073,-0.0383,-0.1418,-0.015,0.0086,0.0545,-0.0854,0.01,0.0118,-0.0545,0.0198,-0.2812,0.0322,0.4773,0.0191,-0.0595,-0.1016,-0.0141,-0.0585,-0.0458,-0.5823,-0.0142,0.0996,0.0256,-0.0077,0.0815,0.0576,-0.0121,-0.0171,0.0051,0.1191,0.0375,-0.0588,0.0755,-1.2267,0.0134,-0.0282,0.1135,0.0268,0.0966,0.0804,-0.008,0.0511,-0.0185,-0.0364,0.0077,-0.0318,-0.1003,-0.0085,0.0063,-0.0836,-0.0481,-0.0519,0.0435,0.0874,0.0097,0.1138,-0.0151,-0.0514,-0.18,0.007,0.2271,-0.0255,0.0119,-0.1849,-0.0209,-0.0053,-0.0493,-0.5246,0.0013,0.086,-0.0312,-0.0238,0.023,0.0124,-0.0475,-0.0334,-0.0348,0.0447,-0.0352,-0.0048,-0.0633,-1.0298,0.0078,-0.0029,0.1132,0.0186,0.0216,0.001,-0.0133,0.0113,0.0484,0.0169,-0.0491,0.0176,0.0047,0.008,0.0121,-0.0177,0.0134,-0.0477,0.0002,0.001,-0.0074,-0.0077,-0.0205,-0.0073,-0.0002,-0.0109,0.0124,0.0037,-0.011,0.021,0.0288,0.0038,0.0066,0.0007,-0.0069,-0.0188,-0.0318,0.0107,0.0134,0.0308,0.0076,0.0208,0.033,-0.0013,-0.0038,-0.0385,0.0232,0.0276,-0.0028,0.0118,0.0237,-0.0083,0.0062,-0.0123,-0.0115,0.0119,0.0178,0.0505,0.0093,0.0267,2.5452,-2.1441,-1.8198,-1.4528,-1.3563,0.391,1.4184,-4.2048,0.821,3.716,-3.0769,-0.7498,1.5085,-0.1349,-1.1,-0.3116,0.5622,-2.4597,1.4478,0.8276,1.1735,1.4805,1.6855,1.5756,-1.8128,1.98,0.3794,-1.0629,0.3508,0.3622,1.3052,2.3071,0.0417,-0.8099,-0.6153,0.5367,-0.3334,1.127,-2.6851,-0.1385,-0.1346,0.5369,1.891,0.7992,0.7642,0.4486,0.3498,-1.4596,-1.886,1.1468,0.6525,1.8707,1.3101,-1.9699,-1.7152,-0.5249,-1.3403,-1.5288,-0.2705,2.069,-0.7833,-1.377,-0.0704,1.4602,-2.549,0.4152,0.7622,-1.409,-1.5824,0.1351,-0.4484,-1.5156,1.9996,-1.3109,-1.7341,-0.6093,-1.8487,1.5064,-1.3798,0.7471,-1.8975,-1.3667,1.5272,-0.7701,1.3462,-1.2067,-0.0283,1.4651,-2.2116,-2.4659,-0.3574,1.7895,-2.8667,-1.1829,-1.4449,1.5067,0.0093,-0.0002,0.0078,0.0304,-0.0005,0.0108,0.0036,0.0039,0.0154,-0.0022,0.0255,0.0201,0.0194,0.019,-0.0046,-0.0341,0.0054,-0.0052,-0.0163,-0.0059,0.0097,-0.142,0.0217,0.0182,0.0099,-0.0018,0.0268,-0.0349,0.0146,0.0003,-0.0039,-0.0009,-0.0196,-0.0053,0.0018,-0.0208,-0.0051,-0.0145,0.0155,0.0012,0.0108,0.0006,0.0038,-0.0117,-0.0023,-0.0342,-0.0235,0.0061,-0.0416,0.0991,-0.0168,0.0068,-0.0125,0.028,0.0345,0.04,0.0032,-0.0016,-0.0459,-0.0094,-0.0116,0.0498,-0.1034,-0.0057,0.0361,0.0187,-0.0518,0.0285,-0.0453,-0.035,0.0198,-0.0496,0.0007,0.0036,-0.0098,0.0083,-0.0369,-0.0335,0.0111,-0.0003,-0.001,-0.0522,0.0227,0.1639,0.0216,0.0079,0.0735,-0.001,-0.0218,0.0209,0.0085,0.0047,-0.0319,0.0094,0.0474,-0.0184],
        b2: [0.3648,0.4604,1.262,0.177,0.0345,0.0045,-2.3982,-0.4043,-0.1346,-0.1261],
    };

    constructor(weights) {
        const w = weights || BikeNN.WEIGHTS;
        this.w = w;
        this.h = new Float32Array(BikeNN.NHID);
        this._t1 = new THREE.Vector3();
        this._t2 = new THREE.Vector3();
        this._t3 = new THREE.Vector3();
    }

    // ---- feature extraction (shared with the offline dataset generator) ----
    static featurize(bike, terrain, input, out) {
        out = out || new Float32Array(BikeNN.NIN);
        const R = terrain.R;
        const up = bike.up;
        const speed = bike.vel.length();
        const vRad = bike.vel.dot(up);
        const rNow = bike.pos.length();
        const gNow = terrain.radiusAtXYZ(bike.pos.x, bike.pos.y, bike.pos.z);
        const alt = rNow - gNow - (CFG.WHEEL_R + CFG.SUS_REST);
        const t1 = BikeNN._s1 || (BikeNN._s1 = new THREE.Vector3());
        const t2 = BikeNN._s2 || (BikeNN._s2 = new THREE.Vector3());
        const t3 = BikeNN._s3 || (BikeNN._s3 = new THREE.Vector3());
        const fwd = bike.fwdFlat(t1);
        const d0 = t3.copy(bike.pos).normalize();
        const right = t2.crossVectors(up, fwd).normalize();
        const ahead = (arc) => {
            const a = arc / R, ca = Math.cos(a), sa = Math.sin(a);
            const d = BikeNN._s4 || (BikeNN._s4 = new THREE.Vector3());
            d.copy(d0).multiplyScalar(ca).addScaledVector(fwd, sa).normalize();
            return terrain.radiusAt(d) - gNow;
        };
        const sideAt = (arc) => {
            const a = arc / R, ca = Math.cos(a), sa = Math.sin(a);
            const d = BikeNN._s5 || (BikeNN._s5 = new THREE.Vector3());
            d.copy(d0).multiplyScalar(ca).addScaledVector(right, sa).normalize();
            return terrain.radiusAt(d) - gNow;
        };
        const h8 = ahead(8), h20 = ahead(20), h40 = ahead(40);
        const hR = sideAt(10), hL = sideAt(-10);
        const cl = (v) => Math.max(-3, Math.min(3, v));
        let o = 0;
        out[o++] = cl(speed / 50);
        out[o++] = cl(vRad / 10);
        out[o++] = cl(bike.vel.dot(fwd) / 50);
        out[o++] = cl(bike.vel.dot(right) / 15);
        out[o++] = cl(alt / 8);
        out[o++] = bike.contacts[0] ? 1 : -1;
        out[o++] = bike.contacts[1] ? 1 : -1;
        out[o++] = cl(bike.pitch / 1.5);
        out[o++] = cl(bike.pitchRate / 5);
        out[o++] = cl(bike.yawRate / 2);
        out[o++] = cl(bike.roll / 0.4);
        out[o++] = cl((bike._slopeF || 0) / 0.5);
        out[o++] = cl((bike._slopeR || 0) / 0.5);
        out[o++] = cl((bike.sink || 0) * 2);
        out[o++] = input.throttle || 0;
        out[o++] = input.brake || 0;
        out[o++] = input.steer || 0;
        out[o++] = input.lean || 0;
        out[o++] = input.boost ? 1 : 0;
        out[o++] = bike.boostFuel;
        out[o++] = bike.crashed ? 1 : 0;
        out[o++] = bike.air ? 1 : 0;
        out[o++] = cl(h8 / 6);
        out[o++] = cl(h20 / 10);
        out[o++] = cl(h40 / 18);
        out[o++] = cl((hR - hL) / 8);
        out[o++] = cl((bike.groundTime || 0) / 0.3);
        out[o++] = input.hop ? 1 : 0;
        return out;
    }

    // local ground slope (pitch, radians, + = rises ahead) along the heading,
    // averaged over +-8 m of arc — used both as a network target and by the
    // rider's slope-aware attitude target
    static groundPitch(bike, terrain) {
        const R = terrain.R;
        const up = BikeNN._g1 || (BikeNN._g1 = new THREE.Vector3());
        const fwd = bike.fwdFlat(BikeNN._g2 || (BikeNN._g2 = new THREE.Vector3()));
        const d = BikeNN._g3 || (BikeNN._g3 = new THREE.Vector3());
        up.copy(bike.pos).normalize();
        const a = 8 / R, ca = Math.cos(a), sa = Math.sin(a);
        d.copy(up).multiplyScalar(ca).addScaledVector(fwd, sa).normalize();
        const hF = terrain.radiusAt(d);
        d.copy(up).multiplyScalar(ca).addScaledVector(fwd, -sa).normalize();
        const hB = terrain.radiusAt(d);
        return Math.atan2(hF - hB, 16);
    }

    // target state of the real bike (same normalisation as the outputs)
    static target(bike, terrain, out) {
        out = out || new Float32Array(BikeNN.NOUT);
        const up = bike.up;
        const g = terrain.radiusAtXYZ(bike.pos.x, bike.pos.y, bike.pos.z);
        const alt = bike.pos.length() - g - (CFG.WHEEL_R + CFG.SUS_REST);
        const cl = (v) => Math.max(-3, Math.min(3, v));
        const fwd = bike.fwdFlat(BikeNN._t1 || (BikeNN._t1 = new THREE.Vector3()));
        const side = BikeNN._t2 || (BikeNN._t2 = new THREE.Vector3());
        side.crossVectors(up, fwd).normalize();
        out[0] = cl(bike.vel.length() / 50);
        out[1] = cl(bike.vel.dot(up) / 10);
        out[2] = cl(alt / 8);
        out[3] = cl(bike.pitch / 1.5);
        out[4] = cl(bike.pitchRate / 5);
        out[5] = cl(bike.yawRate / 2);
        out[6] = bike.air ? 1 : 0;
        out[7] = bike.crashed ? 1 : 0;
        out[8] = cl(bike.vel.dot(side) / 15);
        out[9] = cl(BikeNN.groundPitch(bike, terrain));
        return out;
    }

    forward(feat) {
        const w = this.w, H = BikeNN.NHID, O = BikeNN.NOUT;
        if (!w.W1 || w.W1.length !== H * BikeNN.NIN) return null;
        const h = this.h;
        for (let j = 0; j < H; j++) {
            let s = w.b1[j];
            const off = j * BikeNN.NIN;
            for (let i = 0; i < BikeNN.NIN; i++) {
                const x = feat[i] * (w.inScale ? w.inScale[i] : 1) + (w.inBias ? w.inBias[i] : 0);
                s += w.W1[off + i] * x;
            }
            h[j] = Math.tanh(s);
        }
        const out = new Float32Array(O);
        for (let k = 0; k < O; k++) {
            let s = w.b2[k];
            const off = k * H;
            for (let j = 0; j < H; j++) s += w.W2[off + j] * h[j];
            if (k === 6 || k === 7) {
                out[k] = 1 / (1 + Math.exp(-Math.max(-20, Math.min(20, s))));
            } else out[k] = Math.max(-3, Math.min(3, s));
        }
        return out;
    }

    // human-readable prediction in physical units
    predict(bike, terrain, input) {
        const feat = BikeNN.featurize(bike, terrain, input, this._f || (this._f = new Float32Array(BikeNN.NIN)));
        const y = this.forward(feat);
        if (!y) return null;
        const S = BikeNN.OUT_SCALE;
        return {
            speed: y[0] * S[0],
            vRad: y[1] * S[1],
            alt: y[2] * S[2],
            pitch: y[3] * S[3],
            pitchRate: y[4] * S[4],
            yawRate: y[5] * S[5],
            air: y[6],
            crashed: y[7],
            pCrashed: y[7],
            pAir: y[6],
            vSide: y[8] * S[8],
            groundPitch: y[9] * S[9],
        };
    }
}

// Model-predictive rider on top of the learned behaviour model. The network
// scores a small set of control variations around a stable baseline:
//   throttle 1, steer into the side-slip, and (in the air) a lean chosen by a
//   short ballistic simulation of the pitch so that the residual rotation at
//   touchdown matches the physics landing rule:
//       over = (pitch - groundSlope) + pitchRate * 0.25
// The NN then picks throttle/brake/steer by predicting speed, side-slip,
// attitude vs the future ground slope and crash risk 0.25 s ahead.
class BikeBrain {
    constructor(nn) {
        this.nn = nn || new BikeNN();
        this.timer = 0;
        this.ctl = { throttle: 0, brake: 0, steer: 0, lean: 0, hop: false, boost: 0 };
        this.target = { throttle: 1, brake: 0, steer: 0, lean: 0, hop: false, boost: 0 };
        this.lastPred = null;
        this._s1 = new THREE.Vector3();
        this._s2 = new THREE.Vector3();
        this._s3 = new THREE.Vector3();
        this._s4 = new THREE.Vector3();
        this._s5 = new THREE.Vector3();
    }

    // ballistic landing estimate + lean that nulls the touchdown residual
    _landingLean(bike, terrain) {
        const pos = bike.pos, up = bike.up, R = terrain.R;
        const g0 = terrain.radiusAtXYZ(pos.x, pos.y, pos.z);
        const alt = pos.length() - g0 - (CFG.WHEEL_R + CFG.SUS_REST);
        if (bike.contacts[0] || bike.contacts[1] || alt <= 0.02) return 0;
        const vRad = bike.vel.dot(up);
        const g = CFG.G;
        let t = (vRad + Math.sqrt(Math.max(0, vRad * vRad + 2 * g * alt))) / g;
        t = Math.min(1.6, Math.max(0.02, t));
        const fwd = bike.fwdFlat(this._s1);
        const vFwd = Math.max(0, bike.vel.dot(fwd));
        const arc = vFwd * t, a = arc / R, ca = Math.cos(a), sa = Math.sin(a);
        const landUp = this._s2.copy(up).multiplyScalar(ca).addScaledVector(fwd, sa).normalize();
        const a2 = 8 / R, c2 = Math.cos(a2), s2 = Math.sin(a2);
        const d = this._s3.copy(landUp).multiplyScalar(c2).addScaledVector(fwd, s2).normalize();
        const hF = terrain.radiusAt(d);
        d.copy(landUp).multiplyScalar(c2).addScaledVector(fwd, -s2).normalize();
        const gpLand = Math.atan2(hF - terrain.radiusAt(d), 16);
        let bestLean = 0, bestErr = 1e9;
        const p0 = bike.pitch, pr0 = bike.pitchRate, ws0 = bike.weightShift || 0;
        for (let li = -10; li <= 10; li++) {
            const lean = li / 10;
            let p = p0, pr = pr0, ws = ws0;
            const steps = Math.max(1, Math.round(t / 0.02)), h = t / steps;
            for (let k = 0; k < steps; k++) {
                ws += (lean - ws) * Math.min(1, 7 * h);
                pr += ws * 9.5 * h;
                pr -= pr * (lean !== 0 ? 0.5 : 2.4) * h;
                pr = Math.max(-8.5, Math.min(8.5, pr));
                p += pr * h;
            }
            let miss = p - gpLand;
            miss = ((miss + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
            const err = Math.abs(miss + pr * 0.25) + Math.abs(lean) * 0.04;
            if (err < bestErr) { bestErr = err; bestLean = lean; }
        }
        return bestLean;
    }

    control(bike, terrain, dt) {
        this.timer -= dt;
        if (this.timer <= 0) {
            this.timer = 0.05;                    // re-plan 20 times per second
            const up = bike.up;
            const fwd = bike.fwdFlat(this._s2);
            const left = this._s1.crossVectors(up, fwd);
            const vSide = bike.vel.dot(left);
            const slopePitch = BikeNN.groundPitch(bike, terrain);
            const slopeSide = Math.atan(bike._slopeR || 0);
            const baseSteer = THREE.MathUtils.clamp(-vSide * 0.24, -0.7, 0.7);
            const air = !bike.contacts[0] && !bike.contacts[1];
            const airLean = air ? this._landingLean(bike, terrain) : 0;
            // downhill speed management: long descents at 40 m/s launch the
            // bike off every ripple and every landing is a dice roll
            const speed = bike.vel.length();
            let bThr = 1, bBrk = 0;
            if (!air && slopePitch < -0.15 && speed > 28) { bThr = 0.25; bBrk = 0.15; }
            const base = { throttle: bThr, brake: bBrk, steer: baseSteer,
                           lean: airLean, hop: false, boost: 0 };
            let best = base, bestScore = -1e9, bestPred = null;
            const pBase = this.nn.predict(bike, terrain, base);
            const overBase = pBase
                ? (pBase.pitch - pBase.groundPitch) + pBase.pitchRate * 0.25 : 0;
            // the neural model supervises the baseline: on a normal line it
            // leaves the stable controls alone; only when it forecasts a
            // crash or a bad touchdown attitude does it search for a safer
            // throttle / brake / steering blend.
            const risky = !pBase || pBase.pCrashed > 0.4 || Math.abs(overBase) > 0.8;
            const tryCand = (c) => {
                const p = this.nn.predict(bike, terrain, c);
                if (!p) return;
                let score = Math.min(p.speed, 55);
                score += c.throttle * 3.0;
                score -= p.pCrashed * 150;
                score -= Math.abs(p.pitch - p.groundPitch) * 8;
                const over = (p.pitch - p.groundPitch) + p.pitchRate * 0.25;
                score -= Math.abs(over) * 12;
                score -= Math.abs(p.vSide) * 0.5;
                score -= Math.abs(c.steer - baseSteer) * 1.0;
                const leanNeed = Math.abs(slopeSide + 0.35 * Math.atan2(
                    Math.max(0, bike.vel.dot(fwd)) * p.yawRate, CFG.G));
                score -= Math.max(0, leanNeed - CFG.LEAN_MAX * 0.9) * 30;
                score -= c.brake * 2.0;
                if (c === base) score += 2.0;
                if (score > bestScore) { bestScore = score; best = c; bestPred = p; }
            };
            if (pBase) tryCand(base);
            if (risky) {
                for (const ds of [-0.3, 0.3]) {
                    const st = THREE.MathUtils.clamp(baseSteer + ds, -1, 1);
                    tryCand({ throttle: 1, brake: 0, steer: st, lean: airLean, hop: false, boost: 0 });
                    tryCand({ throttle: 0.55, brake: 0, steer: st, lean: airLean, hop: false, boost: 0 });
                }
                tryCand({ throttle: 0.55, brake: 0, steer: baseSteer, lean: airLean, hop: false, boost: 0 });
                tryCand({ throttle: 0, brake: 0, steer: baseSteer, lean: airLean, hop: false, boost: 0 });
                tryCand({ throttle: 0, brake: 0.45, steer: baseSteer, lean: airLean, hop: false, boost: 0 });
                if (air) {
                    for (const dl of [-0.5, 0.5]) {
                        tryCand({ throttle: 1, brake: 0, steer: baseSteer,
                                  lean: THREE.MathUtils.clamp(airLean + dl, -1, 1),
                                  hop: false, boost: 0 });
                    }
                }
            } else {
                // predicted safe: optionally use boost on flat ground
                if (Math.abs(slopePitch) < 0.12 && bike.boostFuel > 0.3 && !bike.boostVis
                    && pBase && pBase.pCrashed < 0.05) {
                    tryCand({ throttle: 1, brake: 0, steer: baseSteer,
                              lean: airLean, hop: false, boost: 1 });
                }
            }
            if (!bestPred) bestPred = pBase;
            this.target.throttle = best.throttle;
            this.target.brake = best.brake;
            this.target.steer = best.steer;
            this.target.lean = best.lean;
            this.target.boost = best.boost;
            this.target.hop = false;
            this.lastPred = bestPred || this.lastPred;
        }
        // smooth blending between re-plans (no discrete staircase on slopes)
        const k = Math.min(1, 20 * dt);
        const c = this.ctl, t = this.target;
        c.throttle += (t.throttle - c.throttle) * k;
        c.brake += (t.brake - c.brake) * k;
        c.lean += (t.lean - c.lean) * k;
        c.steer += (t.steer - c.steer) * k;
        c.boost = t.boost;
        c.hop = false;
        return c;
    }
}
