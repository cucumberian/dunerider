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
        inScale: [4.06469,2.09372,4.02775,23.86675,2.28129,1.06468,1.07809,1.3695,2.385,9.23491,1.06772,3.69925,3.05627,3.83248,2.21632,3.92145,3.14343,1.84667,3.18251,9.76195,5.82248,2.0578,2.64217,1.96396,2.13185,1.5595,0.66503,3.81306],
        inBias: [-1.34625,-0.07734,-1.26826,0.08686,-0.47564,0.36834,0.40551,-0.02309,0.02124,-0.00294,0.00188,-0.16025,0.01658,-0.66693,-1.5339,-0.34906,0.00249,0.01211,-0.35091,-9.30229,-0.17501,-0.77841,-0.02863,-0.00773,0.01429,0.0265,0.11327,-0.28096],
        W1: [-0.1384,-0.7286,0.1607,-0.0977,-0.2657,-0.569,0.0914,3.6885,2.4901,-0.1198,0.0931,-0.0843,-0.0218,0.5358,-0.0287,-0.0789,-0.0311,0.3828,-0.1363,-0.1407,-1.2041,0.0455,-0.5126,0.0323,0.1001,-0.0407,-0.1521,0.0889,0.2213,-0.7604,-0.1297,0.3457,-2.8376,1.3862,0.2345,0.179,-0.2739,0.3128,-0.1181,-0.1661,0.2367,-1.1898,-0.1979,-0.0519,-0.0124,0.0596,0.024,0.004,-0.1324,-0.2035,1.7367,-0.3883,-0.0074,0.2341,-0.3665,0.0973,-0.4704,-0.6853,-1.0009,-0.1169,-2.3909,0.5533,1.2396,-0.7264,0.7427,-0.0238,-0.4467,0.0032,-0.2935,2.0322,0.04,0.0334,0.2852,-0.1409,-0.0842,-0.1257,-0.2362,-0.0319,-0.7017,0.321,-0.0143,-0.3534,-0.3862,-0.3673,0.6477,-2.0464,-0.1686,-0.1439,-0.9032,-0.0887,-0.1265,-0.394,-0.1249,0.1706,0.0483,0.3297,0.0326,-0.3447,-0.2086,-0.1211,-0.1402,0.0755,-0.2968,-0.2439,-0.0768,0.1773,-0.8039,0.0261,-0.0493,-0.2457,1.0566,-0.398,-0.4355,-0.7853,-0.946,-0.0102,-1.6033,1.0013,-0.1996,-0.2101,0.2344,0.1552,0.1544,0.2099,0.1679,-1.1523,-0.1614,-0.0676,0.1285,0.0995,-0.1071,0.0369,1.1412,0.2211,0.6854,0.0228,0.1533,0.0605,-0.7202,-0.1323,0.0061,0.7365,0.0397,-0.1148,2.6526,1.0476,1.0056,-0.1098,-0.3036,-0.0006,-0.0407,0.0271,0.0689,0.4147,0.2923,0.4493,-0.0217,0.4357,-0.1526,-0.2258,-0.1371,0.0798,-0.4055,0.0208,0.2261,-0.1796,0.4476,-2.6742,0.1502,-0.2872,0.9176,-0.8583,1.292,-0.1143,0.1333,0.1232,0.0503,-2.1087,-0.0617,-0.5784,0.0801,-0.3241,-0.872,-0.2255,-0.7698,0.399,0.3097,0.3102,-0.9124,-0.1748,0.3598,0.2036,0.1759,-0.6797,0.2075,-0.0604,0.2914,0.1921,-0.336,0.0724,-0.7686,1.0928,1.3465,0.9196,0.0915,-0.1897,-0.2361,0.1973,-0.1206,0.7725,-0.024,-0.1911,0.1063,-0.1351,-0.1149,-0.0253,-0.0457,0.5988,-0.6994,-0.9921,-0.0064,0.1825,2.7743,-0.8449,-0.0735,0.5263,0.0451,0.2898,1.132,-0.3134,0.2747,1.7176,0.2605,-0.5111,-0.7286,0.6036,-1.0844,0.5337,0.2826,0.4958,0.1877,-0.1578,0.2605,-0.0735,-0.4353,0.2139,-0.0847,-0.5785,-0.6608,0.1079,0.4268,0.7056,-0.2528,0.1521,0.1791,-0.1598,1.5859,-0.0576,-0.1704,-4.0876,-1.3155,-0.0973,0.1229,-0.0572,0.0745,-1.0201,-0.0021,-0.083,-0.0107,-0.073,-0.0369,0.0291,0.6022,-0.2127,1.1814,-0.3641,0.1644,0.312,-0.2325,0.0709,0.8267,-0.2946,0.1392,0.1462,-0.9672,-0.0664,0.2728,0.4381,-0.1028,-0.3434,0.2614,0.4023,-0.2224,-0.3185,-0.0637,-0.0577,0.2656,0.3532,0.111,-0.1445,-1.422,0.2808,-0.9335,-0.4238,-0.0008,-0.7027,0.6181,-0.1392,0.6349,-0.0882,0.4679,0.3968,-3.9072,0.0284,-0.8878,-0.5152,-0.1051,0.2539,-0.1765,-0.1379,0.0006,-0.4898,-0.2682,-0.2178,-0.0458,-0.1273,-0.314,0.2756,1.0575,0.1347,0.0343,-0.0497,-0.0787,0.0132,-1.0987,-0.3624,0.2703,-0.6375,0.6084,-0.077,0.6603,0.0752,0.0688,0.0709,0.1182,-0.1977,-0.2343,-0.0824,-0.3143,-0.0118,-0.1367,-0.0774,0.0144,0.0562,0.3524,0.1265,0.7281,-0.3004,-0.7657,-0.0763,0.0104,-0.0716,0.0677,0.1982,0.2292,-0.8476,0.139,0.4077,0.4137,0.5539,0.112,1.7263,-0.4911,0.0533,-0.1469,-0.2983,0.1541,-0.4288,0.1779,0.2052,-0.3355,-0.4476,0.0497,-0.0514,0.1206,-0.4378,0.268,0.1298,0.1686,-0.0123,-0.058,0.0259,0.3208,-0.3576,-0.2275,-0.1883,1.0246,1.0677,0.8487,0.958,0.7221,0.3464,0.3406,-0.0213,0.1389,0.5209,0.1014,0.2172,0.0269,0.2084,-0.0677,0.179,1.4211,-0.4595,-0.3432,0.2504,-0.1334,-0.0123,0.9712,-1.8621,-0.0572,-0.5756,0.3462,0.0288,-0.8727,0.0767,-0.0003,-0.3297,-0.6219,0.5594,0.2984,0.2477,-0.025,0.1021,-0.1331,0.5245,0.8665,0.3371,-0.3106,0.0336,0.7643,0.3085,-0.5569,-0.1679,0.2176,-0.0762,0.6421,-0.2002,0.2273,-0.3312,0.1308,-0.2344,-1.9469,0.6263,0.1945,-3.9691,-1.4,-0.246,-0.2091,0.1445,0.0155,0.3146,0.1191,-0.1946,0.1031,-0.2072,-0.1242,0.2464,-1.1113,0.1278,-0.1226,0.1638,-0.0773,-0.1482,-0.128,-0.2856,0.5675,-0.1691,-0.5221,-0.2733,-1.939,0.2476,1.3206,-1.9768,-0.0469,0.3889,0.5298,-0.1282,0.1548,0.1113,0.1275,0.0916,0.1959,-0.2189,-0.0981,-0.0071,-0.4592,0.018,0.8017,-0.3151,0.0949,0.5039,-0.6914,0.0326,-0.306,0.1926,0.6942,0.2167,1.1031,0.2165,0.2705,-0.6269,0.02,-0.0657,-0.1657,-0.1333,0.1397,-0.0819,-0.492,-0.3974,-0.2517,0.1454,-0.5992,-0.2471,-1.5743,0.2076,-2.0466,-0.1351,0.237,-0.2288,-0.1067,-0.0882,0.11,1.1369,-0.0062,0.4473,0.4826,-0.3982,-0.7309,0.7668,-0.1133,0.3959,0.5632,0.0371,0.3728,-0.7047,-0.005,-0.1676,1.0629,-1.1744,-0.0975,0.4922,-0.5886,0.272,-0.0891,-0.4578,0.3064,-0.4061,1.0048,-0.3748,-0.7438,-0.4273,-0.7877,-0.458,0.3702,0.3652,0.041,-0.053,-0.0522,-0.0625,0.4152,-0.238,0.0615,0.2228,0.0403,-0.2387,0.7256,0.1608,-0.3168,-0.3956,-0.9909,0.0491,-1.2304,0.0312,0.1024,0.2845,-0.403,0.1116,-0.7181,0.2609,0.3212,-0.2122,0.4885,-0.3397,0.342,0.4326,0.2884,0.3786,0.4019,0.3737,-0.0633,0.2261,0.439,0.8008,0.3965,-0.1788,-0.8848,0.0115,-0.3748,-0.5257,-0.3777,-0.0124,0.1483,0.2242,0.169,-0.3425,-0.3987,-0.0333,0.0122,-0.0127,1.3302,-0.1603,0.1131,1.0096,0.2512,-0.0859,-0.0461,0.0494,-0.0137,0.0571,-0.3454,-0.0644,-0.2005,0.384,-0.0499,0.067,0.2018,-0.2828,1.4609,-0.3931,-0.23,0.0657,-0.0412,0.2059,-0.5847,1.1397,-0.3716,0.1242,1.4775,0.3399,0.3339,-0.3457,0.4208,-0.1235,-0.0643,-0.0392,0.2462,-0.0844,0.5303,1.7036,-0.0743,0.3356,-0.0499,-0.1718,-0.4922,0.5388,-0.7541,0.3225,-0.0471,-0.2288,-0.7534,-1.1872,0.1463,-0.2613,-0.5258,-0.0689,-3.6296,0.2692,0.5805,0.4303,0.6236,-0.3692,-0.3257,-0.2724,-0.136,0.0293,-0.3003,0.1725,-0.3439,0.2672,-0.1423,-0.2641,-0.2788,-0.0189,-0.2917,-0.1383,0.4641,-0.1927,-0.4074,0.0932,0.1119,1.8401,0.0015,0.133,1.5394,0.1897,0.0621,-0.4279,0.2348,0.1788,0.0332,-0.0856,0.0166,1.1659,0.2115,0.1379,-0.0341,0.0923,-0.1749,0.0052,-1.7535,0.0541,-0.0468,-0.0564,0.1154,-0.0404,0.1913,0.1437,-0.1637,0.345,-0.2308,0.4879,0.6037,-0.4565,0.0666,1.105,0.5423,-0.1503,-0.6216,-0.1128,-1.2152,0.927,-0.1439,0.0961,0.0895,0.3684,-1.4661,-0.2864,-0.1781,0.0554,0.0892,0.2361,-0.2929,-1.0661,0.3101,0.2816,0.0809,-0.1683,-0.1432,0.0515,-0.4594,-0.0183,-0.0228,0.1055,0.03,0.0228,0.0012,0.001,0.0358,0.0059,0.0286,0.0615,0.0307,-0.0218,-0.0035,0.0261,-0.0328,0.2042,-0.0242,0.0663,0.0027,-0.0044,-0.0034,-0.3255,-0.1482,-0.4254,-0.5943,0.135,-1.1711,0.2554,0.3866,-1.6805,-1.1332,0.2938,0.555,0.0451,0.4531,0.2115,0.3716,0.1087,-0.032,0.5751,0.087,0.1631,-0.6438,-0.4116,-2.2331,-0.1972,0.0467,0.0844,-0.3637,0.1036,-0.3127,0.6436,0.3185,-0.1284,2.0556,-0.9578,-1.0814,0.1962,-0.3332,0.4074,0.2877,0.4336,0.1754,1.0058,0.043,-0.1173,0.1755,0.0998,-0.0174,0.039,-0.4719,-0.0936,-1.9193,-0.1844,-0.2455,-1.2261,-0.0161,-0.2357,0.5283,-0.1439,0.7222,0.043,1.9383,-1.2928,-1.386,-0.5178,-0.1651,0.0965,-0.6713,-0.3307,0.118,-0.2257,-0.44,-0.1902,0.1906,-0.3956,-0.0126,-0.4347,-0.1874,-0.0342,0.7314,0.0473,0.2479,0.7269,0.6695,-0.3023,-0.0088,-0.1584,0.0716,0.0004,0.8677,-0.9401,-0.9186,0.0883,0.2429,-0.0358,-0.0719,0.0153,-0.0072,-0.3432,-0.0401,-0.0525,0.0498,-0.0051,-0.0358,0.0242,0.0317,-0.6349,0.1436,-0.2121,0.0976,0.0033,-4.0707,-2.976,-0.1715,0.6493,-0.3881,-0.2803,-0.4321,0.2098,-0.1317,2.7175,0.4198,-0.0212,0.1058,0.1809,0.2742,0.225,-0.6688,-0.5187,-0.2313,0.6634,0.2072,-0.0332,-1.015,0.2306,-0.0754,-0.6715,0.5855,-0.1787,0.1196,-0.5179,0.2203,-0.3606,-0.1472,-0.055,0.0123,0.0055,-0.1485,-0.1758,0.2279,0.0536,0.0308,0.0074,0.0638,-0.1151,0.1266,0.0242,-0.0089,0.3376,0.0538,0.0882,-0.5074,-0.4848,0.3342,-0.2187,-0.0153,-0.0086,-0.1504,0.1647,-0.4302,0.4093,-0.0416,0.1627,1.0004,-0.2675,-0.4301,0.4019,0.0118,-0.778,-0.3146,-0.5733,0.6966,-0.0602,-0.1101,0.0308,0.4017,1.0211,0.1389,0.8333,0.9547,-0.2911,1.19,1.0794,0.0377,0.3485,0.6331,-0.3224,0.1718,-0.0514,-0.1486,-0.0554,0.2017,0.4045,0.4435,-0.3121,-0.3757,0.0128,0.0586,0.0181,0.0532,0.5475,0.0443,0.0336,0.0099,0.0338,-0.0131,0.0509,0.0804,-0.4408,0.0512,0.0558,-0.071,-0.0249,0.1162,0.1341,-0.4338,-0.6898,0.1364,-0.0147,0.6169,-0.2699,0.265,0.4553,-0.2304,-0.9005,-0.699,-0.0045,0.0553,0.4892,0.4075,-0.3995,-1.0215,-0.3023,1.2388,-0.0465,0.2202,0.4677,0.0772,0.8044,-0.2488,-0.432,-0.098,0.0402,-0.9232,-0.6463,-0.1766,-0.0896,-1.2116,0.5378,-0.1745,-0.0363,0.0672,0.6651,0.2322,-0.3113,0.3717,0.4553,-0.9772,-0.4324,-0.3901,0.0009,0.0799,0.6531,-0.7818,0.5688,-0.698,0.1864,0.4175,-0.902,-0.2903,-0.0694,0.1313,0.4132,0.1043,-0.1509,-0.4976,-0.012,-0.2525,0.1379,-0.3536,0.2669,0.1762,0.0103,0.1527,0.1415,0.0759,0.1426,-0.0789,0.1773,-0.0809,0.2441,-1.1691,-0.1869,-0.2998,0.0525,0.0896,-0.0553,-0.173,-1.0417,-0.3001,0.0556,0.2096,0.7226,-0.6561,0.2901,-0.0282,-0.514,0.2872,0.0005,-0.0535,0.0598,0.1929,0.3424,0.5904,0.242,-0.1904,0.2959,0.4327,1.2348,0.2169,-0.8419,-0.7386,-0.2832,0.3215,-1.6266,1.1006,0.4136,-0.4517,-0.3633,0.0277,-0.0717,-3.3915,0.2521,0.2659,0.5975,0.3833,0.0266,0.3313,0.1953,0.1724,0.1379,-0.9026,-0.1383,0.1824,0.2637,0.1376,-0.0455,-0.281,-0.659,0.9554,0.3096,0.0483,0.0687,0.0921,-0.8589,-0.1686,-0.2584,-0.2797,0.1934,-2.7466,-0.0684,0.4177,2.9128,1.0105,-0.2703,-0.7727,-0.1738,-0.1283,0.2642,0.1664,0.1171,0.4426,0.18,-2.4353,-0.7488,0.3973,-0.3114,1.8282,0.0958,-0.2202,0.0921,-0.4451,0.1529,-0.3553,-0.1309,0.314,0.0456,4.014,-0.2654,-0.8918,0.25,0.1624,0.0311,0.0004,0.1679,-0.1135,-0.2624,-0.0372,-0.0597,-0.0179,0.0449,0.1464,-0.1508,0.1934,0.1519,-0.1148,-0.1315,0.0094,0.2302,-0.0876,-0.0334,0.1238,0.2047,-0.053,-0.0333,0.2197,0.0435,0.0041,0.0922,0.075,-0.0065,-0.0033,-0.0126,-0.0235,0.0024,-0.0226,-0.0382,-0.0247,0.0651,0.022,-0.0264,0.1224,-0.1942,-0.0053,0.0009,-0.0114,-0.0083,0.0218,0.2617,-0.1927,0.0269,0.6796,0.2649,-2.1635,-0.144,-0.0183,-4.3117,-0.4464,0.0997,-0.2232,-0.0012,-0.1997,-0.1897,-0.1766,0.176,-0.1193,-0.1566,0.4419,0.225,-1.2161,-0.0317,-0.7265,0.2142,0.0494,0.6822,-0.3537,0.2832,-0.0016,0.0769,0.6746,0.9706,0.3533,0.2012,0.0168,-0.2578,0.4112,0.9798,-0.2992,0.4553,0.1735,-0.7367,0.0504,-0.0607,0.0217,-0.1094,-0.2011,-0.0817,-0.9976,0.1129,0.4905,0.4631,-0.0418,-0.7055,-0.8014,0.1955,0.3015,-0.8476,0.3626,0.1658,1.6482,1.2293,0.2277,-0.3239,-0.0901,-0.2636,0.1535,0.7336,-0.2571,0.0385,-0.4582,-0.5875,-1.6424,0.3575,0.3998,-0.7357,0.2202,0.2535,0.689,0.437,0.2534,-0.0563,0.1843,-0.2297,0.6883,-0.9348,0.8637,0.3119,-1.2153,-0.2855,-0.1748,0.6194,-0.2069,-0.1049,0.2261,0.4912,-0.487,0.4605,-0.7398,-0.0298,0.1553,0.4401,-0.2843,-0.0978,2.0849,-0.1971,1.3346,0.1105,-0.225,0.3645,-0.4061,-0.1642],
        b1: [1.0475,-0.466,-0.8208,0.2563,-0.5851,0.6421,0.5602,-0.6308,0.6998,1.075,0.7916,-0.4893,-1.3024,0.5916,0.054,-0.1628,1.6739,0.2,-0.4523,-0.0122,0.6699,-0.2423,-0.7345,-0.7056,-0.0194,1.7584,0.65,1.1697,1.2566,0.0923,1.017,0.504,0.9862,0.8359,-0.2091,1.1817,-0.4106,0.0222,1.3494,-0.438,0.3976,0.9893,-0.0924,-0.6705,1.327,0.6689,-0.508,-0.7965],
        W2: [0.0207,0.005,-0.0077,-0.0058,-0.0618,0.0651,0.0349,0.0067,0.0033,-0.0342,0.0318,0.0193,0.0573,0.0303,-0.0015,0.004,0.0167,0.0566,-0.0013,-0.0061,-0.0259,-0.0374,-0.0667,-0.0469,0.0023,-0.0127,-0.0136,-0.073,-0.0179,0.0043,0.0285,0.0064,-0.0184,0.0139,-0.0032,-0.0348,-0.0299,-0.0447,0.1023,-0.0204,0.0033,0.0058,0.0268,0.1971,0.0237,0.057,0.0117,0.0244,-0.0167,0.0929,0.0154,-0.0163,-0.0124,0.0242,-0.0112,0.0178,-0.0049,-0.023,0.0022,0.0077,-0.1908,-0.135,-0.0822,-0.0913,0.0181,-0.0029,-0.0588,0.0323,-0.0659,-0.0087,-0.0369,0.0476,0.0486,-0.0018,-0.0165,-0.0807,-0.0218,-0.0623,-0.0052,-0.0421,0.0285,-0.2656,0.01,-0.0002,-0.0568,-0.0435,0.385,-0.0025,-0.0473,-0.0199,-0.0501,1.0086,-0.0315,0.0021,-0.0338,0.0062,0.0113,-0.0006,0.0144,-0.0126,-0.0055,0.1319,0.0114,-0.0073,-0.006,0.0206,0.0009,0.0003,0.0704,0.0205,0.12,-0.0092,0.0001,-0.0345,0.0334,0.0333,0.0472,0.0618,0.0492,0.0196,-0.0786,-0.02,0.0065,-1.0842,0.0141,0.0199,0.0219,0.1287,-0.0096,-0.0503,0.008,-0.1346,0.0405,-0.0047,0.0462,0.0038,0.0084,-0.027,-0.0324,-0.1862,0.0027,0.0189,0.0156,-0.0164,0.0283,0.0079,-0.0094,-0.0307,0.0012,-0.1011,-0.0165,0.0137,0.0072,-0.025,0.0218,-0.0971,-0.0026,0.1302,0.2879,0.0245,0.0022,-0.0784,0.0389,-0.0092,0.0361,0.0986,0.07,0.0019,-0.1035,-0.0253,-0.0111,0.7829,-0.0097,0.0217,0.0117,-0.0112,0.1012,0.3151,0.0063,-0.8288,0.0233,-0.0105,-0.0185,0.0048,-0.0308,0.0229,-0.2999,1.1428,-0.0286,-0.0169,-0.0043,0.0414,-0.0476,-0.0094,0.022,0.0024,0.0084,-0.0167,-0.0216,0.0275,-0.0311,0.078,0.0259,-0.0507,0.0517,-0.0405,0.2211,-0.01,0.034,-0.0446,0.0333,-0.0433,0.0138,0.0241,-0.0077,0.0382,-0.0138,0.0353,0.0103,0.5741,-0.0062,0.0094,0.0178,0.0309,-0.0224,0.4471,0.0357,-0.6257,-0.0112,-0.0004,-0.0861,0.04,0.0775,0.0193,-0.0863,0.8444,0.0104,-0.0199,0.0158,0.0257,-0.0064,-0.0069,-0.0179,0.0262,-0.0158,-0.01,-0.0128,0.0008,-0.0073,0.0032,-0.0251,0.0096,-0.0099,0.012,0.0011,-0.0512,-0.0128,-0.0099,0.0112,-0.0422,-0.0508,0.0174,0.0255,0.0152,-0.0033,0.0032,0.0068,-0.0031,0.0211,0.0026,-0.001,-0.003,0.02,-0.0168,-0.0232,0.0031,0.0121,0.024,0.0196,0.0079,-0.0097,0.0037,-0.0144,0.0155,0.018,-0.0038,0.0257,-0.0201,2.3905,-2.2006,-2.0071,-1.8234,-1.9144,-0.3951,0.6549,-2.1649,0.7175,4.0178,-1.6319,-1.6455,2.497,0.3355,-0.1419,0.1008,0.4704,-2.1854,0.8495,0.8153,1.0711,0.229,1.656,1.2559,-1.3046,1.8697,0.7565,-1.6459,0.7914,1.9015,1.7482,3.3817,-0.4586,-1.1563,-0.193,0.6609,-0.4933,1.1064,-1.55,-0.1505,-0.3293,0.4449,2.2679,1.3667,0.5148,1.234,0.9137,-0.6312,-2.785,1.2126,0.1351,0.8201,1.3794,-2.3233,-1.3924,-0.1672,-1.4025,-1.5561,0.5713,2.0498,-0.8778,-1.4297,-2.0417,1.2698,-3.0879,0.2522,1.1652,-1.2021,-1.3222,1.256,0.0384,-0.8194,2.6313,-0.2528,-0.9913,-0.394,-1.855,0.0242,-0.8421,1.0755,-1.7957,-0.9495,1.6522,-1.1383,1.5657,-1.2867,-1.3648,1.56,-1.5555,-2.1801,-0.1467,0.5262,-3.1458,-2.0796,-1.3107,1.3567,0.002,-0.003,0.002,-0.0131,0.0062,-0.0064,0.0045,0.0015,0.0023,-0.0042,0.0063,0.0034,-0.0005,0.0047,-0.0004,0.0013,-0.0021,0.0022,0.0051,0.0158,0.0171,-0.0075,-0.0046,0.0003,0.0003,0.0079,0.002,0.0089,0.0067,0.0015,-0.0073,-0.0025,-0.0033,-0.0018,0.0152,0.0006,-0.0061,-0.013,-0.019,0.0041,0.0004,-0.0084,-0.0005,-0.0405,0.0001,0.0056,-0.0016,0.0168,0.0096,0.0198,0.0008,-0.0354,0.0064,-0.001,0.0204,-0.028,-0.0103,-0.0032,-0.0395,-0.0208,-0.0931,-0.0107,-0.0246,0.0353,0.0354,0.0427,-0.0715,0.0154,-0.0285,-0.0255,0.0546,-0.0177,-0.0294,0.0058,0.0223,0.0651,-0.0565,-0.0008,0.0017,-0.0144,-0.017,0.0347,0.0063,0.0429,0.0305,-0.0019,-0.009,-0.0141,0.0441,0.0209,0.0123,-0.0011,-0.0211,0.0343,0.0431,0.0178],
        b2: [0.3598,0.4352,1.0448,0.1837,0.0757,0.0037,-2.1207,-0.656,-0.0229,-0.0935],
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
            const budget = Math.max(0.1, CFG.LEAN_MAX - Math.abs(slopeSide));
            // steer no harder than the remaining lean budget allows
            const maxSteer = Math.min(0.75, budget * 1.2);
            const baseSteer = THREE.MathUtils.clamp(-vSide * 0.24, -maxSteer, maxSteer);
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
                const leanNeed = Math.abs(slopeSide + Math.atan2(
                    Math.max(0, bike.vel.dot(fwd)) * p.yawRate, CFG.G));
                score -= Math.max(0, leanNeed - CFG.LEAN_MAX * 0.85) * 30;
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
