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
        inScale: [3.99322,2.15185,3.97285,21.8302,2.3069,1.05861,1.07087,1.38422,2.37725,8.37828,2.78988,3.98852,3.23436,3.89511,2.2142,3.86896,3.15245,1.86689,3.19812,8.24015,5.157,2.06327,2.76001,2.08503,2.26539,1.59218,0.66224,3.77086],
        inBias: [-1.31641,-0.05899,-1.25122,0.05956,-0.47461,0.35039,0.38589,-0.07453,-0.02005,-0.01773,0.00711,-0.11568,-0.0107,-0.67848,-1.53092,-0.356,0.01087,-0.01509,-0.34871,-7.78909,-0.19965,-0.77011,-0.01037,-0.01007,-0.00754,-0.02272,0.10802,-0.28469],
        W1: [0.0256,-0.0093,0.3734,0.2166,-1.1667,0.0507,-0.4634,3.6825,1.9734,-0.0327,-0.3687,-0.2638,0.2917,-0.2218,-0.0525,0.0535,0.083,0.2385,-0.0389,-0.1679,-1.2006,0.5961,-0.2577,0.2235,0.2535,-0.1685,-0.177,-0.3226,0.319,-0.2619,0.1653,0.1591,-1.7836,1.0153,0.4519,-0.0352,0.0319,0.3083,-0.1838,-0.4439,-0.1471,-0.697,-0.1324,0.0105,-0.0947,0.1112,-0.1438,0.0149,0.5742,0.4851,1.9975,0.0253,-0.1074,0.269,-0.0407,0.2985,0.0843,0.7316,-0.9046,0.2138,-1.6593,1.2469,0.2563,-0.345,0.7016,-0.3489,0.1254,0.0957,-0.1639,1.0192,-0.3122,0.0984,0.1141,-0.0033,-0.0581,0.1663,0.0395,-0.0028,-0.6277,-0.1404,0.098,-0.7062,-0.6989,0.1697,-0.0067,-0.4901,-0.8277,0.1323,0.0529,0.8778,-0.0241,0.2922,-0.2848,0.1498,0.1433,-0.1289,0.2404,-0.1278,0.0201,-0.0713,0.0088,0.03,-0.0297,-0.0877,0.1258,0.5824,0.4443,0.0985,-0.2727,-0.1362,-0.3562,0.0085,0.7688,-0.8712,0.1882,-0.1051,-2.3953,-0.1881,0.286,-0.6162,0.0378,-0.1576,0.0998,0.2315,0.076,-1.459,-0.2306,-0.1462,0.089,-0.1352,-0.0048,0.3789,0.0657,0.328,0.6435,-0.5043,-0.0926,0.0636,-0.3772,-0.343,0.1669,0.1675,0.4779,0.1603,3.6452,0.7187,1.0616,0.019,-0.2929,0.1287,0.3554,0.1221,-0.4268,0.9356,0.0171,-0.0907,-0.2538,0.2712,-0.0138,0.2524,-0.5317,0.2977,-0.6242,-0.3041,0.0746,-0.0261,0.9618,-1.3818,-0.0906,-0.2858,1.0109,-0.5395,0.8201,-0.709,-0.1124,-0.2489,0.2258,-1.1852,0.9519,0.2621,0.2049,-0.2308,0.1794,0.1044,0.1835,0.6462,0.1823,-0.292,-0.4444,0.2398,0.5273,0.123,0.3765,0.6829,-0.2678,0.2666,0.2176,0.2488,-0.2307,-0.0082,-0.4848,1.2891,1.2018,0.2415,-0.1805,-0.22,-0.3738,0.0139,-0.1101,0.4704,0.1242,0.0901,0.0283,-0.1005,-0.0464,-0.23,0.24,0.8701,-0.1821,-0.1591,0.1154,0.0599,4.4619,-0.8983,0.178,-0.2263,0.0815,0.8245,0.3022,-0.3384,-0.7082,1.0869,-0.3093,0.0835,0.065,0.2808,-0.034,-1.0474,0.1551,0.5821,0.9071,0.4765,0.4053,0.0784,-0.7421,0.0582,-0.1109,-0.0474,0.1742,0.6617,0.421,-0.0604,-0.3382,0.3445,0.2634,0.1466,0.8905,0.1401,-0.3744,-3.5349,-2.1695,0.2506,0.1435,-0.0179,-0.0113,-0.9942,-0.046,0.0555,-0.0467,-0.0986,0.0773,-0.0209,0.6279,-0.1055,0.9176,-0.0669,-0.058,0.2789,-0.048,0.193,0.9708,-1.1252,0.1716,0.2591,-0.4333,-1.0124,0.3712,-0.1194,-0.0505,-0.3362,-0.6002,0.0092,0.2443,-0.2824,0.2488,0.0648,0.1555,-0.0737,-0.0527,0.0732,-1.0786,0.1021,-0.6678,0.2407,-0.1065,-0.2652,0.3526,-0.0122,0.6304,0.3184,-0.1818,0.6058,-3.1842,-0.6738,-0.3045,0.0144,0.0056,0.0386,-0.307,0.0487,0.3678,0.2414,-0.1254,0.0743,-0.418,0.5167,0.0703,0.0804,0.931,0.1446,-0.3905,0.1952,0.2122,0.1861,-0.9428,-0.2851,-0.0675,-0.6039,0.8337,-0.0947,2.017,-0.3242,-0.3453,0.4324,-0.0012,0.0121,-0.2678,0.3711,-0.0005,0.0601,-0.0807,-0.1929,-0.0853,-0.0179,0.1315,-0.368,0.6813,-0.5055,-0.1319,-0.3999,0.0128,-0.0738,0.3061,0.4294,0.1727,-0.1969,0.1703,-0.0688,-0.4727,0.39,0.3858,2.0367,-0.2735,-0.1554,-0.1561,0.1316,-0.3324,0.4898,-0.321,-0.0184,-0.0982,-0.3418,0.3829,-0.0215,-0.4529,0.127,1.6518,-0.0357,0.0316,0.522,-0.3499,0.0981,-0.1526,0.1982,-0.1162,0.0719,0.3918,1.3026,1.2067,0.7095,0.3937,0.1089,-0.0612,0.0616,0.0083,0.0458,-0.1225,0.0709,-0.0411,0.0327,0.0421,-0.1148,-0.9051,0.182,-0.3735,0.262,-0.0924,-0.0618,0.5254,-1.8275,0.2087,-0.8694,0.5324,0.1376,0.3565,0.0553,0.3085,-0.1709,0.1666,0.0634,0.3613,-0.0309,-0.4819,0.3754,-0.2425,-0.189,-0.0726,0.0366,0.0195,0.1804,0.9123,0.278,-0.517,0.2265,0.1632,-0.0005,0.2668,0.0597,-0.2979,-0.4017,-0.2822,0.0544,-0.4986,-0.1901,0.3698,-3.4941,-0.0243,-0.1249,-0.054,0.1385,-0.0943,0.3027,0.1055,0.3744,-0.2357,0.8697,0.418,0.2422,-1.3101,0.4657,-0.4838,0.4958,0.0241,0.4669,0.352,0.0633,0.2861,-0.3347,-0.1185,0.0356,-1.2347,0.8354,1.0953,-2.2426,0.0108,0.4356,0.4387,-0.2194,0.0659,-0.478,-0.2309,-0.1336,0.0028,-0.2416,-0.0358,0.0933,-0.7325,0.0202,0.8042,0.411,-0.0548,0.2726,-0.2188,2.2883,0.2562,0.3745,0.8978,0.1209,0.7014,0.1018,0.5363,0.1663,0.155,-0.7277,-0.4804,0.0637,-0.3585,-0.1197,0.3117,0.2503,-0.4294,0.3654,-0.0794,0.2984,-0.832,0.2207,-0.9558,-0.5014,0.2461,-0.3736,0.0625,0.1331,-0.1525,1.5566,-0.1904,0.4061,1.8503,0.5256,0.1108,0.5239,-0.3219,-0.5557,0.027,0.7679,-0.1537,0.0189,-0.0185,-0.295,0.2903,-0.0471,0.5208,-0.5161,0.3446,-0.0596,0.5372,-0.2129,-0.435,0.5634,0.0502,0.8898,-0.1903,-0.453,-0.4908,-0.7717,-0.5319,0.0718,-0.7598,0.2121,-0.557,0.1315,0.6657,-0.1733,-0.1047,-0.2382,0.3275,-0.0253,0.0743,-0.4992,0.4743,-0.5125,-0.8174,-0.244,-0.3272,-0.2519,0.5833,-0.6374,-1.0708,-0.5899,-0.5487,-0.1376,-0.0043,-0.1775,1.3939,0.0107,0.1899,-0.1742,0.4506,-0.438,-0.5345,0.1465,-0.3489,-0.0581,0.9109,1.1662,0.075,-0.1018,0.0868,-0.5571,0.2987,-0.4025,1.2953,0.4638,0.2613,0.1428,0.3302,-0.0848,-0.8497,1.2799,-0.0371,0.3726,1.2839,0.7634,0.3147,0.5726,0.7993,-0.0311,-0.0804,-0.1293,0.2385,-0.5699,-0.3654,-0.1938,0.1339,-0.1573,-0.5681,-0.0777,0.2064,0.6084,1.1928,-0.045,-0.3326,-0.1949,-0.2337,0.1293,-0.8217,0.6993,0.329,-0.0425,1.0132,0.8556,0.3637,-0.307,0.1367,0.3363,0.0842,-0.002,0.0203,0.0794,-0.0578,-0.0629,0.0812,0.3346,0.1044,0.1866,-0.6198,1.5437,-0.7107,0.1437,0.1123,0.1291,0.2064,-0.895,0.0959,0.1487,-0.4319,0.0225,-4.6973,1.1127,0.7007,0.2912,0.0255,-0.0652,-0.2337,0.0766,-0.1697,-0.0257,0.0213,-0.046,-0.0098,-0.052,0.2004,-0.0123,-0.144,0.7187,-0.122,0.0439,0.1145,0.0327,-0.7604,0.0076,-0.1082,1.8,0.1864,0.6282,2.4965,-0.237,0.0115,-0.2454,0.2998,0.3835,0.096,-0.244,0.2118,0.5201,0.2525,0.0519,-0.2164,-0.0264,-0.0276,-0.473,-1.2851,-0.2113,0.113,-0.0016,0.0073,-0.0621,-0.2351,0.0504,0.0802,0.1946,0.567,-0.1707,1.6039,0.2417,0.9085,0.1806,-0.0087,-0.6023,0.3066,-0.7142,-0.7784,0.1569,-0.1693,0.0702,-0.0063,-0.1386,-0.4732,0.0993,-0.0736,0.293,0.8056,0.2724,-0.5232,-0.5254,-0.5983,0.8089,0.7612,0.7101,0.3742,0.0775,-0.2094,0.8546,0.3261,0.03,-0.4124,0.3786,0.397,-0.0394,-0.2031,-0.8205,0.3563,0.1506,-0.0877,0.1749,-0.2335,0.4948,-0.5995,0.8468,0.0613,-0.6782,0.0523,0.3677,-0.7426,-0.7384,-0.6054,-0.2508,-0.5454,0.4174,-0.0323,-0.3656,0.176,0.191,-0.2032,-0.1941,-0.781,-0.1501,0.1164,-0.5419,-0.096,-0.2671,-0.0672,-0.3547,-0.0321,0.2144,-0.7762,0.1598,-0.824,0.2036,0.0603,-0.0238,0.2312,-0.1383,0.0242,-0.567,0.3616,-0.7759,3.0614,-0.3493,-0.2959,-0.4598,-0.2564,-0.4325,0.2532,-0.1259,-0.1318,0.6309,-0.3165,-0.0676,0.2352,-0.2757,-0.2118,0.2915,0.9575,0.1713,-1.6605,0.6323,0.0779,0.0917,0.389,-0.0443,0.0512,0.6044,0.9614,0.319,1.9256,-0.7375,-0.6433,-0.1764,0.0214,0.1095,-0.733,-0.2589,-0.5603,-0.2308,-0.5675,0.0925,0.0495,-0.8193,0.5572,-0.0989,-0.0092,0.114,1.2332,-0.2293,0.4966,-0.0759,-0.7508,0.0129,0.1669,0.8235,-0.0067,-0.1227,3.1206,-0.8704,-1.1716,-0.0696,0.1789,-0.3745,-0.3193,-0.0555,-0.1702,0.9301,-0.0569,0.0105,-0.2177,-0.0688,-0.0292,0.1982,1.1642,-0.0,-1.2818,0.1715,-0.131,-0.8114,-0.4788,-1.5623,-0.2436,0.5233,-0.4673,0.2385,0.5224,-0.8984,0.2455,1.6301,0.1454,-0.3167,-0.1101,0.578,0.2265,0.8004,0.5732,-0.355,0.0816,-0.0635,0.622,-0.0978,-0.2466,0.3205,-1.0235,-0.159,-0.2374,-0.2466,0.0955,0.4444,0.0039,-0.1386,-0.1169,0.0338,-0.4312,-0.048,-0.1091,-0.054,-0.0114,0.0245,-0.0356,-0.0342,0.0264,0.1048,-0.0089,-0.0115,-0.0222,-0.0144,-0.0085,-0.0154,0.1444,-0.0276,0.1193,0.0266,0.0238,0.0311,-0.0613,-0.0462,0.4137,-0.2614,0.7878,0.5915,-1.0207,0.2694,0.0795,1.0724,-0.667,0.353,0.4164,0.4184,0.0647,-0.3487,0.0456,0.321,-0.1103,-0.2224,0.3321,-0.2716,0.4583,0.0969,1.4784,-0.1761,-0.2349,0.6138,0.5694,0.1486,-0.1057,0.0455,-0.3224,0.1448,-0.2439,0.8124,1.2217,-0.9018,-0.7031,-0.1705,-1.2201,0.8814,-0.1298,0.6612,0.3944,-0.3734,-0.2188,-0.8984,-0.1911,-0.4378,0.1591,-0.0664,0.7489,0.9819,0.4442,-0.0632,0.03,0.1252,-0.1884,0.298,-0.0362,0.5241,1.4475,-0.581,0.0299,0.3702,-0.3967,0.2175,-0.2596,0.4405,-0.3041,-0.4398,0.0117,-0.2963,-0.5172,0.2315,0.4211,-0.002,-0.1976,-0.3595,1.6659,-0.2483,-0.2039,0.3352,0.3313,-0.161,-0.8467,-0.2259,-0.0968,-0.0754,0.764,0.5032,-0.447,0.9015,0.6215,0.9152,0.1924,0.1553,-0.4553,0.254,0.0721,0.2713,0.2356,-0.0205,0.3773,0.5909,-2.0697,-0.172,-0.1311,-0.2171,-0.2696,-1.2103,0.0611,-0.096,0.0445,0.0955,-0.299,-0.2038,-0.2796,-0.1145,-0.0818,0.2807,0.4837,0.068,0.0397,0.0821,0.2075,-0.1008,-0.0214,0.0755,-0.089,0.0323,0.1073,-0.0664,-0.6891,-0.8358,-0.0883,0.0636,0.0657,-0.0434,-0.3161,-1.5009,-0.1427,0.0651,-0.1153,0.0592,-0.4976,0.5442,0.5011,0.0153,-0.0431,0.2608,0.5921,-0.2786,0.3277,0.695,0.1411,0.2616,-0.4465,-0.1316,0.8951,-0.1239,1.0753,-0.298,-0.9274,-0.5257,-0.1753,-0.4214,0.7647,-0.5089,0.2507,-0.1962,0.3285,-0.274,-3.7768,0.6394,0.4965,0.1732,-0.118,-0.0098,-0.0018,0.056,-0.096,0.6734,-0.3746,-0.081,-0.1079,-0.093,0.1244,0.2544,0.0854,-0.2228,-0.0849,-0.0283,0.1052,0.2344,0.4219,-1.1771,0.2444,-0.3273,0.2255,-0.2957,-0.2618,-0.8523,-0.0493,3.9168,1.5771,0.007,0.2236,0.1536,-0.1901,0.1016,-0.0714,0.054,-0.3847,0.5829,-1.4352,0.0691,-0.9848,-0.1928,-0.3621,-0.433,0.1626,-0.3131,0.0539,0.1794,-0.0486,-0.141,0.6167,-0.1904,3.7793,-0.5142,-0.5003,0.4194,0.1047,0.2004,0.452,-0.0513,0.1279,-0.7847,-0.1705,-0.0581,0.0562,-0.0563,0.07,0.2032,0.8401,0.6462,0.2536,0.2536,-0.0753,-0.0646,0.2032,-0.3374,-0.064,-0.1727,0.2004,-0.03,-0.2639,-0.6756,-0.7253,0.0955,0.2059,-0.0275,0.0257,-0.0247,-0.0186,-0.0978,0.0099,-0.0566,0.0241,0.0617,-0.0002,0.0418,0.6415,0.0544,0.142,-0.0834,0.0306,0.012,-0.1662,1.1175,-0.085,-0.4596,0.4531,0.3899,-3.0183,0.1817,0.586,-3.5491,-1.7624,0.2319,-0.0003,-0.2732,0.3353,-0.6897,0.0994,0.1931,-0.0425,0.0389,-0.1646,0.0284,-0.6869,0.2653,-0.8188,-0.1232,-0.1534,-0.1549,-0.4209,0.0349,0.0055,-0.7839,0.7042,0.1063,0.1968,-0.167,-0.6039,-0.5665,1.0248,0.1075,-0.3925,-0.2551,0.048,-0.3156,0.0455,-0.4498,0.1843,-0.4309,0.4054,-0.374,-1.3554,-0.2656,0.5635,0.8012,-0.5225,0.1374,-0.3718,-0.3929,-0.1184,-0.8225,0.1417,0.3575,1.5265,0.0006,-0.2784,-0.2234,0.282,0.2783,-0.0945,-0.0975,0.9357,0.732,-0.8505,0.3099,-0.5021,-0.6419,0.5028,-0.0261,0.3421,-0.1269,0.6363,-0.143,0.0906,-0.1144,-0.6869,-0.3313,0.2087,-1.4415,-0.3804,0.0557,-1.8299,-0.2436,-0.5978,0.1194,0.0764,-0.0114,-0.1668,-0.138,0.1551,-1.0308,-0.1141,-0.0298,-0.0883,-0.0961,-0.0144,0.0032,1.1928,0.4359,1.4852,0.5178,0.2222,0.2792,0.3638,-0.2377],
        b1: [0.5354,-1.0564,-0.1996,0.2659,-0.6795,0.7029,0.593,-0.9181,0.936,0.8486,0.6959,0.396,-0.4125,1.2285,-0.0163,-0.5242,0.6113,0.4024,-1.1693,0.51,0.6686,-0.7647,-0.4193,-0.9617,-0.2531,1.3556,0.2858,0.2479,0.3761,0.0366,0.5672,0.1953,0.7983,1.7081,-0.5281,0.2367,-0.4401,0.6053,1.066,-1.0783,-0.4055,1.0332,-0.3588,-0.1836,1.1906,1.4077,0.1234,-1.1729],
        W2: [0.0393,0.0254,-0.0177,-0.0771,-0.0016,0.0238,0.0227,0.0213,-0.0106,-0.0002,0.0402,-0.0005,0.0483,0.0242,0.0163,0.018,-0.0117,0.0307,0.0229,-0.0031,0.0117,-0.0298,-0.008,0.0024,-0.015,-0.0025,0.0172,0.0566,-0.0855,-0.0148,0.0308,0.0234,0.0109,-0.0952,0.0197,0.0162,-0.0209,-0.0168,-0.0219,-0.0119,0.0242,-0.0123,-0.0147,0.0084,0.0378,0.0659,-0.0019,-0.0189,0.0354,0.0902,0.0562,-0.2723,-0.0635,-0.0458,-0.0008,-0.0061,-0.044,0.022,-0.0956,0.0502,-0.098,-0.026,-0.0425,-0.2258,-0.0923,0.0151,-0.0163,0.0338,-0.0346,-0.063,0.0182,0.0656,0.0623,-0.0474,0.0402,0.0524,-0.1059,-0.0186,0.0482,0.0028,0.0452,-0.2284,-0.0,-0.0048,0.0384,-0.0718,-0.0089,-0.0423,-0.0117,-0.0625,-0.0596,-0.0818,-0.0355,-0.0617,-0.0196,-0.0203,-0.0048,-0.0273,-0.0246,0.0008,-0.0497,0.0201,0.008,0.0075,0.0101,0.0104,-0.0008,-0.0359,0.048,-0.0122,-0.0738,0.0133,-0.0025,-0.0107,0.0254,0.0189,-0.0034,-0.0003,0.0146,0.0278,-0.0132,0.014,0.0013,-0.0055,0.0158,-0.0049,0.0009,0.0017,-0.0151,-1.2553,-0.0224,0.0001,0.0108,0.0069,-0.0368,-0.0183,-0.0268,0.0086,0.053,-0.1233,-0.0198,0.0171,0.0292,-0.0101,0.0665,0.0584,-0.053,0.105,-0.0849,0.0003,-0.0004,0.052,0.0222,-0.0469,0.0033,0.0698,-0.1202,0.1054,0.717,-0.0144,-0.0804,-0.0742,0.0467,0.0316,-0.0367,-0.0023,-0.008,0.0041,-0.1349,-0.0481,0.0015,0.0319,-0.0147,0.0614,0.0075,-0.0627,0.0477,-0.4096,0.0284,-0.0079,0.0146,0.0465,0.2733,0.025,0.0045,0.0562,-0.1596,1.0802,-0.0559,-0.0328,-0.0344,0.0057,-0.0424,0.0491,0.0019,0.0427,-0.0366,0.0311,0.01,0.0535,0.0285,0.0815,-0.008,0.0446,-0.011,-0.0164,0.4969,0.0541,0.0598,0.0084,0.0571,0.0081,-0.06,0.0152,0.0269,0.054,-0.0616,0.0176,-0.0073,-0.035,-0.1082,-0.0304,-0.0048,-0.0155,0.0129,-0.1743,-0.0718,-0.0265,-0.0214,0.0193,0.3336,0.0079,0.0006,0.0101,-0.0771,0.8447,-0.0141,0.023,-0.0329,0.0003,-0.0169,0.0053,-0.0152,0.0097,-0.0104,0.0045,-0.0175,-0.0119,-0.0715,0.0259,-0.0354,0.0422,0.0265,0.0161,0.0187,-0.015,0.0226,0.0243,0.053,-0.0138,0.0246,-0.0032,-0.0163,-0.0084,0.0061,0.0158,-0.0145,0.0225,0.0277,-0.0099,-0.0086,0.0086,-0.0076,0.0047,0.0114,-0.0067,0.05,-0.0042,-0.002,0.0255,-0.0058,0.0573,-0.0075,0.0349,-0.0069,0.0021,0.0356,0.0081,1.3877,-2.3263,-2.0896,-2.2561,-1.2766,-0.6674,0.5839,-3.4284,0.7988,3.6796,-2.7176,-1.3324,1.7233,0.1604,-0.4507,0.1461,0.8165,-1.7907,1.7417,0.722,0.4485,0.3654,1.6043,2.1618,-1.433,1.9949,0.6003,-1.3115,1.4482,0.8503,1.1155,1.7422,0.2628,-1.9295,-0.7138,0.586,-0.2352,1.1737,-2.3892,-0.4377,-0.8088,1.2312,2.4648,0.2025,0.7701,0.5079,0.7982,-1.7238,-2.144,0.2074,-0.1026,0.614,1.9875,-2.4931,-1.2385,-0.5531,-1.3312,-1.9257,-0.1509,1.5496,-0.4757,-1.618,-2.1986,1.4558,-2.1491,-0.6942,-0.746,-1.5278,-1.4563,1.326,0.5818,-0.7865,2.3661,-0.4516,-1.5206,-1.2863,-0.1466,1.6613,-1.5222,0.9785,-1.8005,-0.9562,1.4853,-1.3987,1.5244,-1.0858,-0.698,1.7108,-2.1562,-1.6151,0.8277,0.5748,-2.7104,-1.8811,-1.4411,1.3284,0.0025,-0.0088,0.0146,0.0107,0.0054,0.0104,0.0068,0.0007,0.0227,-0.006,0.0087,-0.0032,-0.015,-0.0091,-0.0038,0.0178,-0.0074,-0.0052,-0.0098,0.0093,-0.0104,0.0019,0.0081,-0.0068,-0.0028,0.0032,0.0042,-0.0051,0.0046,-0.0044,0.0001,0.0031,0.0037,-0.0015,0.0036,0.0021,-0.0101,-0.0034,-0.0037,-0.0059,-0.0012,-0.0133,-0.006,-0.0057,0.0079,0.0046,-0.0066,0.0022,0.0018,0.0169,-0.0125,0.0312,0.0252,0.0064,0.0246,-0.0025,-0.0157,-0.0004,-0.0135,0.0067,-0.0761,0.0401,-0.0327,-0.0026,-0.0001,0.0038,-0.0436,-0.0032,-0.0075,0.0421,0.0292,-0.0181,-0.0175,0.0005,0.0269,-0.0424,-0.0914,-0.0181,0.0168,-0.0153,-0.0087,0.0877,0.0069,0.0334,0.0641,0.0122,0.0111,-0.0237,0.0171,0.0082,0.027,-0.0289,-0.0177,0.0194,-0.0063,0.0174],
        b2: [0.3884,0.3181,1.3866,0.3154,0.0476,0.0078,-1.9003,-0.7947,-0.0168,-0.0929],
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
            const baseSteer = THREE.MathUtils.clamp(-vSide * 0.24, -0.7, 0.7);
            const air = !bike.contacts[0] && !bike.contacts[1];
            const airLean = air ? this._landingLean(bike, terrain) : 0;
            const slopePitch = BikeNN.groundPitch(bike, terrain);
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
